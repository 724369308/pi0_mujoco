#!/usr/bin/env python
"""
LoRA Fine-Tuned pi0 Deployment with MuJoCo Rollout.

Loads the LoRA fine-tuned pi0 model and runs 50 evaluation episodes
in the MuJoCo simulation environment. Reports success rate at the end.

Usage:
    python deploy_lora.py --checkpoint ./ckpt/pi0_omy_lora/step_020000/lora_weights.pt
"""

import os

# Auto-configure HuggingFace mirror (same as original training environment)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import argparse
import random
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm

from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.common.datasets.utils import dataset_to_policy_features
from lerobot.common.policies.pi0.configuration_pi0 import PI0Config
from lerobot.common.policies.pi0.modeling_pi0 import PI0Policy
from lerobot.configs.types import FeatureType
from peft import LoraConfig, inject_adapter_in_model

from mujoco_env.y_env2 import SimpleEnv2
from torchvision import transforms
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(description="Deploy LoRA fine-tuned pi0 in MuJoCo")
    parser.add_argument("--checkpoint", type=str, default="./ckpt/pi0_omy_lora/step_020000/lora_weights.pt",
                        help="Path to LoRA weights checkpoint")
    parser.add_argument("--num_episodes", type=int, default=50,
                        help="Number of evaluation episodes")
    parser.add_argument("--max_steps", type=int, default=200,
                        help="Maximum steps per episode")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    return parser.parse_args()


def get_default_transform(image_size: int = 224):
    """Torchvision transform: PIL -> FloatTensor [0,1], C×H×W"""
    return transforms.Compose([
        transforms.ToTensor(),
    ])


def main():
    args = parse_args()
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ==========================================
    # 1. Load dataset metadata
    # ==========================================
    print("\n[1/4] Loading dataset metadata...")
    dataset_meta = LeRobotDatasetMetadata("omy_pnp_language", root="./omy_pnp_language")
    features = dataset_to_policy_features(dataset_meta.features)
    output_features = {k: v for k, v in features.items() if v.type is FeatureType.ACTION}
    input_features = {k: v for k, v in features.items() if k not in output_features}
    print(f"  Input: {list(input_features.keys())}")
    print(f"  Output: {list(output_features.keys())}")

    # ==========================================
    # 2. Load model + LoRA adapter
    # ==========================================
    print("\n[2/4] Loading pretrained pi0 + LoRA adapter...")
    pi0_cfg = PI0Config(
        input_features=input_features,
        output_features=output_features,
        chunk_size=5,
        n_action_steps=5,
        device=device.type,
    )
    policy = PI0Policy.from_pretrained(
        "lerobot/pi0",
        config=pi0_cfg,
        dataset_stats=dataset_meta.stats,
    )
    policy.to(device)

    # Inject LoRA adapters (must match training config)
    lora_config = LoraConfig(r=16, lora_alpha=16, target_modules="all-linear", lora_dropout=0.0, bias="none")
    policy = inject_adapter_in_model(lora_config, policy)

    # Load trained LoRA weights — auto-discover checkpoint if path is wrong
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        # Try to find the latest checkpoint automatically
        ckpt_dir = Path("./ckpt/pi0_omy_lora")
        if ckpt_dir.exists():
            step_dirs = sorted(ckpt_dir.glob("step_*"))
            if step_dirs:
                # Prefer lora_weights.pt over full folders
                for sd in reversed(step_dirs):
                    candidate = sd / "lora_weights.pt"
                    if candidate.exists():
                        checkpoint_path = candidate
                        break
                if not checkpoint_path.exists():
                    checkpoint_path = step_dirs[-1] / "lora_weights.pt"
        if checkpoint_path.exists():
            print(f"  Auto-discovered checkpoint: {checkpoint_path}")
        else:
            print(f"  WARNING: No checkpoint found at {Path(args.checkpoint).resolve()}")
            print(f"  WARNING: Searched in {ckpt_dir.resolve()} — no lora_weights.pt found either!")
            print(f"  WARNING: Using untrained base model (will not produce good results)")
    
    if checkpoint_path.exists():
        lora_state = torch.load(checkpoint_path, map_location=device)
        policy.load_state_dict(lora_state, strict=False)
        print(f"  LoRA weights loaded: {checkpoint_path}")

    num_trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in policy.parameters())
    print(f"  Trainable: {num_trainable:,} / {total_params:,} ({num_trainable/total_params*100:.2f}%)")

    IMG_TRANSFORM = get_default_transform()

    # ==========================================
    # 3. Evaluation loop
    # ==========================================
    print(f"\n[3/4] Starting evaluation ({args.num_episodes} episodes)...")
    print(f"[4/4] MuJoCo viewer will open. Close viewer to stop early.")
    print("=" * 60)

    success_count = 0
    episode_results = []

    for episode_idx in range(args.num_episodes):
        # Initialize environment
        xml_path = "./asset/example_scene_y2.xml"
        env = SimpleEnv2(xml_path, action_type="joint_angle")
        env.reset(seed=episode_idx)

        policy.reset()  # Clear action queue
        policy.eval()
        episode_success = False

        for step in range(args.max_steps):
            env.step_env()

            if env.env.loop_every(HZ=20):
                # Get state + images
                state = env.get_joint_state()[:6]
                image, wrist_image = env.grab_image()

                # Process images
                image = Image.fromarray(image).resize((256, 256))
                image = IMG_TRANSFORM(image)
                wrist_image = Image.fromarray(wrist_image).resize((256, 256))
                wrist_image = IMG_TRANSFORM(wrist_image)

                # Build input batch
                data = {
                    "observation.state": torch.tensor([state], dtype=torch.float32).to(device),
                    "observation.image": image.unsqueeze(0).to(device),
                    "observation.wrist_image": wrist_image.unsqueeze(0).to(device),
                    "task": [env.instruction],
                }

                # Select action
                action = policy.select_action(data)
                action = action[0, :7].cpu().detach().numpy()

                # Step env
                env.step(action)
                env.render()

                # Check success
                if env.check_success():
                    episode_success = True
                    print(f"  Episode {episode_idx + 1}: SUCCESS at step {step}")
                    break

        if episode_success:
            success_count += 1
        else:
            print(f"  Episode {episode_idx + 1}: FAILED after {args.max_steps} steps")

        episode_results.append(episode_success)

        # Cleanup
        env.env.close_viewer()

    # ==========================================
    # 4. Results
    # ==========================================
    print("\n" + "=" * 60)
    print(f"Evaluation complete: {args.num_episodes} episodes")
    print(f"  Success: {success_count} / {args.num_episodes}")
    print(f"  Success rate: {success_count / args.num_episodes * 100:.1f}%")
    print("=" * 60)

    return success_count / args.num_episodes


if __name__ == "__main__":
    main()
