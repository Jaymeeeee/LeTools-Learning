# Task1 ACT model — step 320000

Final model trained on `task1_parts_pick_fingertips_first_pass_200`: 200 episodes,
100,910 frames, two RGB cameras, and 18-dimensional state/action vectors.
Training completed on 2026-12-04 at 02:37 (Asia/Shanghai).

| Setting | Value |
| --- | --- |
| Training steps | 320,000 (approximately 203 epochs) |
| Batch size | 64 |
| Action chunk / execution steps | 48 / 48 |
| Precision | BF16 |
| Learning rate | 1e-5, ACT preset |
| Backbone | ResNet18, ImageNet pretrained |

This directory contains the model weights, policy configuration, preprocessing
and postprocessing definitions, normalization statistics, and recorded training
configuration. Keep these files together when loading the model.
The three `.safetensors` files are stored using Git LFS.

## Download on another machine

Install Git LFS, then clone the branch:

```bash
# Ubuntu / Debian, if Git LFS is not already installed:
sudo apt install git-lfs
git lfs install
git clone --branch task1-wyx --single-branch git@github.com:Jaymeeeee/LeTools-Learning.git
cd LeTools-Learning
git lfs pull
cd outputs/train/act_task1_20261203/checkpoints/320000/pretrained_model
sha256sum -c SHA256SUMS
```

In an existing checkout, fetch and switch to `task1-wyx`, then run `git lfs pull`.
GitHub access must be configured on the destination machine.

## Paths and provenance

Use this entire `pretrained_model` directory as the policy checkpoint path.
The saved `train_config.json` is the original training record: its absolute
dataset and output paths describe the source server and should be overridden
when reusing the configuration elsewhere.

Future runs use the repository default `outputs/train/act` base directory;
`kuavo_model/train.py` appends a timestamp. Enable training BF16 with
`ACCELERATE_MIXED_PRECISION=bf16` in addition to the policy AMP setting.

The source environment used PyTorch 2.9.1+cu128 and TorchCodec 0.9.1.
This export is suitable for inference and initialization of a new training run.
Exact continuation of the original optimizer state additionally requires the
source checkpoint's `training_state` directory, which is not part of this export.
