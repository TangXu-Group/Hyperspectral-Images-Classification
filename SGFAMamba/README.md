# SGFAMamba

This repository provides the PyTorch implementation of the model proposed in our paper **SGFAMamba: Semantic-Guided Focus-Aware Mamba for Cross-Scene Hyperspectral Image Classification**.(TGRS2026)

![Overview of SGFAMamba](./ALLframework.png)

## Datasets

We conducted experiments on four hyperspectral datasets: Houston, Pavia, HyRank, and YanCheng (YC).

## Requirements

- Python 3
- PyTorch with CUDA
- mamba-ssm with `selective_scan_cuda`
- einops, timm, torch-geometric
- NumPy, SciPy, scikit-learn

## Training

This release contains the model code only. We will release the training configuration files in a future update.
