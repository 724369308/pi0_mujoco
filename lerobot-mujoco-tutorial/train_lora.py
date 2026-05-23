#!/usr/bin/env python
"""
LoRA Fine-Tuning for pi0 using PEFT.

Custom training script that applies LoRA adapters to the pi0 pretrained model,
significantly reducing GPU memory requirements compared to full fine-tuning.

Usage:
    python train_lora.py --config_path pi0_omy_lora.yaml

Requirements:
    - lerobot (installed from requirements.txt)
    - peft (pip install peft)
    - pyyaml
"""

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW

from tqdm import tqdm

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.common.datasets.utils import dataset_to_policy_features, cycle
from lerobot.common.policies.pi0.configuration_pi0 import PI0Config
from lerobot.common.policies.pi0.modeling_pi0 import PI0Policy
from lerobot.configs.types import FeatureType
from lerobot.common.datasets.factory import resolve_delta_timestamps

# PEFT for LoRA
from peft import LoraConfig, inject_adapter_in_model


def parse_args():
    parser = argparse.ArgumentParser(description="LoRA fine-tuning for pi0")
    parser.add_argument("--config_path", type=str, default="pi0_omy_lora.yaml",
                        help="Path to YAML config file")
    return parser.parse_args()


def load_config(config_path):
    import yaml
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()
    cfg = load_config(args.config_path)

    # Device
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("WARNING: CUDA not available, training on CPU (will be very slow)")

    # Seed
    if cfg.get("seed") is not None:
        set_seed(cfg["seed"])

    # ==========================================
    # 1. Load Dataset
    # ==========================================
    print("\n[1/5] Loading dataset...")
    dataset_cfg = cfg["dataset"]
    dataset_meta = LeRobotDatasetMetadata(
        dataset_cfg["repo_id"],
        root=dataset_cfg.get("root", None),
    )

    features = dataset_to_policy_features(dataset_meta.features)
    output_features = {key: ft for key, ft in features.items() if ft.type is FeatureType.ACTION}
    input_features = {key: ft for key, ft in features.items() if key not in output_features}

    print(f"  Dataset: {dataset_cfg['repo_id']}")
    print(f"  Episodes: {dataset_meta.episodes}")
    print(f"  Input features: {list(input_features.keys())}")
    print(f"  Output features: {list(output_features.keys())}")

    # ==========================================
    # 2. Initialize pi0 Policy
    # ==========================================
    print("\n[2/5] Loading pretrained pi0 model...")
    policy_cfg = cfg["policy"]
    pi0_cfg = PI0Config(
        input_features=input_features,
        output_features=output_features,
        chunk_size=policy_cfg.get("chunk_size", 5),
        n_action_steps=policy_cfg.get("n_action_steps", 5),
        device=device.type,
    )

    policy = PI0Policy.from_pretrained(
        "lerobot/pi0",
        config=pi0_cfg,
        dataset_stats=dataset_meta.stats,
    )
    policy.train()
    policy.to(device)

    num_total = sum(p.numel() for p in policy.parameters())
    print(f"  Model loaded: {num_total:,} total parameters")

    # ==========================================
    # 3. Apply LoRA with PEFT
    # ==========================================
    print("\n[3/5] Applying LoRA adapters...")

    # Freeze all base parameters
    for param in policy.parameters():
        param.requires_grad = False

    peft_cfg = cfg.get("peft", {})
    lora_config = LoraConfig(
        r=peft_cfg.get("r", 16),
        lora_alpha=peft_cfg.get("lora_alpha", 16),
        target_modules=peft_cfg.get("target_modules", "all-linear"),
        lora_dropout=peft_cfg.get("lora_dropout", 0.0),
        bias="none",
    )

    print(f"  LoRA rank (r): {lora_config.r}")
    print(f"  LoRA alpha: {lora_config.lora_alpha}")
    print(f"  Target modules: {lora_config.target_modules}")

    # Use inject_adapter_in_model instead of get_peft_model
    # This adds LoRA adapters directly to the model's linear layers
    # WITHOUT wrapping the model in a PeftModel, preserving the original forward()
    policy = inject_adapter_in_model(lora_config, policy)
    policy.to(device)
    policy.train()

    num_trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {num_trainable:,} ({num_trainable/num_total*100:.2f}% of total)")
    print(f"  Estimated adapter size: {num_trainable * 4 / 1024 / 1024:.1f} MB (float32)")

    # ==========================================
    # 4. Setup DataLoader & Optimizer
    # ==========================================
    print("\n[4/5] Setting up dataloader and optimizer...")

    delta_timestamps = resolve_delta_timestamps(pi0_cfg, dataset_meta)
    dataset = LeRobotDataset(
        dataset_cfg["repo_id"],
        delta_timestamps=delta_timestamps,
        root=dataset_cfg.get("root", None),
    )

    dataloader = torch.utils.data.DataLoader(
        dataset,
        num_workers=cfg.get("num_workers", 4),
        batch_size=cfg.get("batch_size", 4),
        shuffle=True,
        pin_memory=device.type != "cpu",
        drop_last=False,
    )
    dl_iter = cycle(dataloader)

    lora_params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = AdamW(lora_params, lr=cfg.get("lr", 2.5e-4))
    grad_scaler = torch.amp.GradScaler(device.type, enabled=False)

    # ==========================================
    # 5. Training Loop
    # ==========================================
    steps = cfg.get("steps", 20000)
    log_freq = cfg.get("log_freq", 50)
    save_freq = cfg.get("save_freq", 5000)
    output_dir = Path(cfg.get("output_dir", "./ckpt/pi0_omy_lora"))
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[5/5] Starting LoRA fine-tuning")
    print(f"  Steps: {steps}")
    print(f"  Batch size: {cfg.get('batch_size', 4)}")
    print(f"  Save to: {output_dir}")
    print(f"  Log freq: {log_freq} steps")
    print(f"  Save freq: {save_freq} steps")
    print("=" * 60)

    step = 0
    progress_bar = tqdm(total=steps, desc="Training")
    train_losses = []
    start_time = time.time()

    while step < steps:
        batch = next(dl_iter)

        # Move to device
        for key in batch:
            if isinstance(batch[key], torch.Tensor):
                batch[key] = batch[key].to(device, non_blocking=True)

        # Forward (AMP disabled for pi0 Paligemma compatibility)
        loss, output_dict = policy.forward(batch)

        # Backward
        grad_scaler.scale(loss).backward()
        grad_scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(lora_params, 1.0, error_if_nonfinite=False)
        grad_scaler.step(optimizer)
        grad_scaler.update()
        optimizer.zero_grad()

        step += 1
        progress_bar.update(1)
        train_losses.append(loss.item())

        # Logging
        if step % log_freq == 0:
            avg_loss = sum(train_losses[-log_freq:]) / min(log_freq, len(train_losses))
            elapsed = time.time() - start_time
            steps_per_sec = step / elapsed if elapsed > 0 else 0
            remaining = (steps - step) / steps_per_sec if steps_per_sec > 0 else 0

            progress_bar.set_postfix({
                "loss": f"{avg_loss:.4f}",
                "steps/s": f"{steps_per_sec:.2f}",
            })
            tqdm.write(
                f"Step {step:6d}/{steps} | "
                f"loss: {avg_loss:.6f} | "
                f"grad_norm: {grad_norm:.2f} | "
                f"lr: {optimizer.param_groups[0]['lr']:.2e} | "
                f"ETA: {remaining/60:.1f}min"
            )

        # Save checkpoint
        if step % save_freq == 0 or step == steps:
            checkpoint_dir = output_dir / f"step_{step:06d}"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

            # Save adapter state dict (LoRA weights ~50MB)
            lora_state_dict = {k: v for k, v in policy.state_dict().items() if 'lora_' in k}
            torch.save(lora_state_dict, str(checkpoint_dir / "lora_weights.pt"))
            tqdm.write(f"  \u2713 LoRA adapter saved: {checkpoint_dir}")
            
            # Also save a merged checkpoint periodically
            if step % (save_freq * 2) == 0 or step == steps:
                merged_dir = output_dir / f"step_{step:06d}_full"
                merged_dir.mkdir(parents=True, exist_ok=True)
                full_state = policy.state_dict()
                torch.save(full_state, str(merged_dir / "full_model.pt"))
                tqdm.write(f"  \u2713 Full checkpoint saved: {merged_dir}")

    progress_bar.close()
    total_time = time.time() - start_time
    print(f"\n{'=' * 60}")
    print(f"Training complete!")
    print(f"  Total time: {total_time/60:.1f} minutes")
    print(f"  Final loss: {train_losses[-1]:.6f}")
    print(f"  LoRA adapter: {output_dir / f'step_{step:06d}'}")
    print(f"  Run deployment with: python -c \"from lerobot.common.policies.pi0.modeling_pi0 import PI0Policy; ...\"")


if __name__ == "__main__":
    main()
