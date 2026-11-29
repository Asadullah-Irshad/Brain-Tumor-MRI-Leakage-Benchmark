# Trained models

Weights (PyTorch `state_dict`, fp32) of the three final EfficientNet-B0 models evaluated on the official test partition in the paper: two-stage fine-tuning on the complete training partition, seeds 0, 1 and 2. They are the exact models reported, not retrained copies.

| File | Seed | Official-test accuracy |
|:--|:--:|:--:|
| `efficientnet_b0__two_stage__s0.pt` | 0 | 95.9% |
| `efficientnet_b0__two_stage__s1.pt` | 1 | 94.9% |
| `efficientnet_b0__two_stage__s2.pt` | 2 | 94.4% |

Load with `build_model("efficientnet_b0", cfg)` from `scripts/common.py` (with `cfg.pretrained = False`) and `model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))`. Input: 224 × 224 RGB image scaled to [0, 1] and normalised with the ImageNet mean and standard deviation. Output order: glioma, meningioma, notumor, pituitary.

These models were trained for a research benchmark and are not intended for clinical use.
