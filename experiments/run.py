"""Run one grokking config: python -m experiments.run --loss fixed --dtype fp32 --eps 1e-8 --seed 0 --out f.json"""
import argparse
from dataclasses import fields

from softmax_fix.grokking import Config, train


def main():
    ap = argparse.ArgumentParser()
    for f in fields(Config):
        typ = (lambda v: v.lower() in ("1", "true", "yes")) if isinstance(f.default, bool) else type(f.default)
        ap.add_argument("--" + f.name.replace("_", "-"), type=typ, default=f.default)
    ap.add_argument("--out", default=None)
    a = vars(ap.parse_args())
    out = a.pop("out")
    r = train(Config(**a), out)
    print(f"{a['task']} {a['loss']} {a['dtype']} eps={a['eps']} seed={a['seed']}: "
          f"test_acc={r['final_test_acc']:.3f} margin={r['final_margin']:.1f} ({r['seconds']:.0f}s)")


if __name__ == "__main__":
    main()
