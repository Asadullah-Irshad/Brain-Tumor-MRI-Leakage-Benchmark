"""Step 5b - measured GPU inference time (third revision)

For each model: wall-clock time of one forward pass of one 224 x 224 image
(batch size 1; median and 95th percentile of --runs passes after --warmup
passes, with CUDA synchronisation before and after each pass), the per-image
time at batch size 32, both in 32-bit floating point, and the size of the
32-bit weight file. The GPU model and library versions are recorded.
Timing does not depend on the values of the weights; if --weights is given,
the trained EfficientNet-B0 weights are loaded.

usage: python scripts/s05b_gpu_latency.py --out results [--weights results/test/efficientnet_b0__two_stage__s0.pt]
"""
import argparse
import os
import tempfile
import time

import numpy as np

from common import MODEL_NAMES, Config, build_model, count_params, environment_info, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--models", nargs="+", default=MODEL_NAMES)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--runs", type=int, default=200)
    a = ap.parse_args()
    import torch
    assert torch.cuda.is_available(), "a CUDA GPU is required"
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    cfg = Config()
    cfg.pretrained = False
    res = {"env": environment_info(), "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version(), "precision": "fp32", "input": [1, 3, 224, 224], "models": {}}

    def bench(model, x, warmup, runs):
        with torch.inference_mode():
            for _ in range(warmup):
                model(x)
            torch.cuda.synchronize()
            ts = []
            for _ in range(runs):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                model(x)
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000)
        return float(np.median(ts)), float(np.percentile(ts, 95))

    for name in a.models:
        model, _ = build_model(name, cfg)
        if name == "efficientnet_b0" and a.weights and os.path.exists(a.weights):
            model.load_state_dict(torch.load(a.weights, map_location="cpu"))
        model.eval()
        r = {"params": count_params(model)}
        with tempfile.TemporaryDirectory() as td:
            f = os.path.join(td, "w.pt")
            torch.save(model.state_dict(), f)
            r["weights_mb"] = os.path.getsize(f) / 1e6
        model = model.to(dev)
        x1 = torch.randn(1, 3, 224, 224, device=dev)
        x32 = torch.randn(32, 3, 224, 224, device=dev)
        r["gpu_ms_median"], r["gpu_ms_p95"] = bench(model, x1, a.warmup, a.runs)
        m32, _ = bench(model, x32, 10, 50)
        r["gpu_batch32_ms_per_image"] = m32 / 32
        res["models"][name] = r
        print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})
        del model
        torch.cuda.empty_cache()
    os.makedirs(a.out, exist_ok=True)
    save_json(res, os.path.join(a.out, "latency_gpu.json"))
    print("wrote", os.path.join(a.out, "latency_gpu.json"))


if __name__ == "__main__":
    main()
