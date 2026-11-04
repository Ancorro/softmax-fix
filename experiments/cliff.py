"""Find the precision cliff c_d: the smallest margin where the target gradient of
PyTorch's F.cross_entropy rounds to exactly zero, per dtype and device.

z = [m, 0, ..., 0] with K classes gives margin m - log(K - 1).
"""
import json
import math
import sys

import torch

from softmax_fix import losses as L


def target_grad(fn, m, k, dtype, device):
    z = torch.zeros(1, k, dtype=torch.float64)
    z[0, 0] = m
    z = z.to(dtype).to(device).requires_grad_(True)
    fn(z, torch.tensor([0], device=device), reduction="sum").backward()
    return z.grad[0, 0].item()


def cliff(fn, k, dtype, device):
    lo, hi = 0.0, 200.0
    if target_grad(fn, hi, k, dtype, device) != 0.0:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if target_grad(fn, mid, k, dtype, device) == 0.0:
            hi = mid
        else:
            lo = mid
    return hi - math.log(k - 1)  # report as a margin


def main(out=None):
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    rows = []
    for device in devices:
        for dtype in [torch.bfloat16, torch.float32, torch.float64]:
            for name in ["torch", "standard", "fixed"]:
                c = cliff(L.HARD_LOSSES[name], 31, dtype, device)
                rows.append({"device": device, "dtype": str(dtype).split(".")[-1], "loss": name, "cliff_margin": c})
                print(rows[-1])
    if out:
        with open(out, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
