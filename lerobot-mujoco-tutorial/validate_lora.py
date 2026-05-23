#!/usr/bin/env python
"""
LoRA validation: MuJoCo rollout with success rate reporting.

Loads LoRA fine-tuned pi0 model and runs N episodes in MuJoCo simulation,
reporting task completion success rate.

Usage:
    python validate_lora.py --checkpoint ./ckpt/pi0_omy_lora/step_020000/lora_weights.pt
"""

import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "/root/gpufree-data/.cache/huggingface")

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
    parser = argparse.ArgumentParser(description="Validate LoRA fine-tuned pi0 in MuJoCo")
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
    """Torchvision transform: PIL -> FloatTensor [0,1], C\u00d7H\u00d7W"""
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

    lora_config = LoraConfig(r=16, lora_alpha=16, target_modules="all-linear", lora_dropout=0.0, bias="none")
    policy = inject_adapter_in_model(lora_config, policy)

    # Auto-discover checkpoint
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        ckpt_dir = Path("./ckpt/pi0_omy_lora")
        if ckpt_dir.exists():
            step_dirs = sorted(ckpt_dir.glob("step_*"))
            for sd in reversed(step_dirs):
                candidate = sd / "lora_weights.pt"
                if candidate.exists():
                    checkpoint_path = candidate
                    break

    if checkpoint_path.exists():
        lora_state = torch.load(checkpoint_path, map_location=device)
        policy.load_state_dict(lora_state, strict=False)
        print(f"  LoRA weights loaded: {checkpoint_path}")
    else:
        print(f"  WARNING: checkpoint not found, using untrained base model!")
        exit(1)

    num = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    total = sum(p.numel() for p in policy.parameters())
    print(f"  Trainable: {num:,} / {total:,} ({num/total*100:.2f}%)")

    IMG_TRANSFORM = get_default_transform()

    # ==========================================
    # 3. Evaluation rollout in MuJoCo
    # ==========================================
    print(f"\n[3/4] Starting MuJoCo rollout ({args.num_episodes} episodes)...")
    print(f"[4/4] The MuJoCo viewer will open for rendering.")
    print("=" * 60)

    # Create environment once and reuse (much faster)
    xml_path = "./asset/example_scene_y2.xml"
    env = SimpleEnv2(xml_path, action_type="joint_angle")

    success_count = 0
    episode_results = []

    for episode_idx in tqdm(range(args.num_episodes), desc="Rollout"):
        env.reset(seed=episode_idx)  # different seed = different mug positions
        policy.reset()  # clear action queue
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

                # Check success
                if env.check_success():
                    episode_success = True
                    break

        if episode_success:
            success_count += 1

        episode_results.append(episode_success)

    # Cleanup
    env.env.close_viewer()

    # ==========================================
    # 4. Results
    # ==========================================
    print("\n" + "=" * 60)
    print(f"LoRA Validation Complete: {args.num_episodes} episodes")
    print(f"  Success: {success_count} / {args.num_episodes}")
    print(f"  Success rate: {success_count / args.num_episodes * 100:.1f}%")
    print("=" * 60)

    return success_count / args.num_episodes


if __name__ == "__main__":
    main()
