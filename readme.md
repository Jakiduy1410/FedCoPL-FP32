# FedCoPL-FP32 (Clean Patched Baseline + Level-2 Optimizations)

Clean, reproducible Pure IEEE-754 FP32 baseline forked/patched from [`krumpguo/FedCoPL`](https://github.com/krumpguo/FedCoPL) (commit `ed7e0e0`), ready for both **Kaggle (`T4 x 2` / `P100` / `T4`)** and **Local Windows/Linux** experimentation.

## What's Fixed (6 Root-Cause Baseline Fixes)
1. **Dirichlet Split Fix (`DIRICHLET_SPLIT_MODE=design_b`)**: Re-seeds `numpy` with `OPTIM_SEED` immediately before `prepare_dataset_UL_fed()` to prevent the upstream `seed=500` override.
2. **Client Optimizer Isolation (`ISOLATE_CLIENT_OPTIM=1`)**: Clears `optim.state` and `optim2.state` before each client's local training to prevent cross-client momentum leakage.
3. **Monotonic 20-Round Cosine Schedule (`MONOTONIC_COSINE_20R=1`)**: Uses continuous `t_total = EPOCHS * round` (200 epochs) instead of resetting LR every 5 rounds.
4. **Gradient Clipping (`GRAD_CLIP_NORM=1.0`) + Standard Weight Decay (`DECAY=0.0005`)**: Prevents `logit_scale=100` gradient spikes and weight shrinkage when loss approaches 0.
5. **Float64 Log-Odds Fallback**: Prevents `ZeroDivisionError` when `softmax == 1.0` in float32 during pseudo-label filtering.
6. **Pure IEEE-754 FP32 (`mixed_precision: 'no'`, `allow_tf32=False`)**: Eliminates FP16 `GradScaler` overflow/step-skipping.

## Level-2 Runtime Optimizations (Lossless)
- **Contiguous `uint8` RAM Image Cache (`RAM_IMAGE_CACHE=1`)**: Preloads CIFAR-10 (~176 MB) into RAM once, eliminating disk I/O bottlenecks.
- **`aug_1 = 0` DataLoader Optimization**: Avoids redundant second image transform when `aug1_transform is None`.
- **Cross-Platform DataLoader (`DL_NUM_WORKERS`)**: Uses `0` on Windows (`nt`) and configurable `DL_NUM_WORKERS` (default `2`) on Linux/Kaggle.
- **LPT Multi-GPU Worker Pool (`PARALLEL_GPU_IDS`)**: Automatically parallelizes 10 clients across `T4 x 2` on Kaggle using Longest Processing Time first scheduling, with seamless 1-GPU fallback.
- **Per-Round Checkpointing & Resume (`ALLOW_RESUME=1`)**: Saves `checkpoint_latest.pt` after each round.

## Branches
- **`main`**: Pure IEEE-754 FP32 baseline (`mixed_precision: 'no'`, `allow_tf32=False`, no `autocast`/`GradScaler`).
- **`amp-fp16`**: Same 100% clean baseline (zero C1/C2/C3 hooks), with built-in **Safe AMP FP16** (`USE_AMP_FP16=1`, `AMP_INIT_SCALE=1024.0`, FP32 master weights, FP32 loss/softmax outside `autocast`, `unscale_` before `clip_grad_norm_`, and `persistent_workers=True`). Set `USE_AMP_FP16=0` to fall back to Pure FP32 at any time.

## Quick Start
```bash
# Pure FP32 baseline (main)
git clone https://github.com/Jakiduy1410/FedCoPL-FP32.git

# Safe AMP FP16 baseline (amp-fp16) — ready for Kaggle T4 & clean C1/C2/C3 hooking
git clone -b amp-fp16 https://github.com/Jakiduy1410/FedCoPL-FP32.git
cd FedCoPL-FP32
pip install -q ftfy regex accelerate PyYAML packaging
```
