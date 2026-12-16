"""Predict grid stability with the trained model.

Examples
--------
Single grid state (p1 is derived from the consumers: p1 = -(p2+p3+p4)):

    python predict.py --tau 2.96 3.08 8.38 9.78 --p -0.78 -1.26 -1.72 \
                      --g 0.65 0.86 0.89 0.96

Batch CSV with columns tau1..tau4, p2..p4 (p1 optional), g1..g4:

    python predict.py --csv my_states.csv --out predictions.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import pandas as pd

from gridstab import config as C
from gridstab.model import GridStabilityPipeline


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(C.MODELS_DIR / "final"))
    ap.add_argument("--csv")
    ap.add_argument("--out")
    ap.add_argument("--tau", nargs=4, type=float, metavar=("T1", "T2", "T3", "T4"))
    ap.add_argument("--p", nargs=3, type=float, metavar=("P2", "P3", "P4"),
                    help="consumer powers (negative)")
    ap.add_argument("--g", nargs=4, type=float, metavar=("G1", "G2", "G3", "G4"))
    args = ap.parse_args()

    if args.csv:
        df = pd.read_csv(args.csv)
    elif args.tau and args.p and args.g:
        df = pd.DataFrame([dict(zip(C.TAU, args.tau)) | dict(zip(["p2", "p3", "p4"], args.p))
                           | dict(zip(C.G, args.g))])
    else:
        ap.error("give --csv or all of --tau/--p/--g")
    df["p1"] = -(df["p2"] + df["p3"] + df["p4"])

    pipe = GridStabilityPipeline.load(args.model)
    df["p_unstable"] = pipe.predict_proba(df).round(4)
    df["prediction"] = ["unstable" if p >= pipe.cfg.threshold else "stable"
                        for p in df["p_unstable"]]
    if args.out:
        df.to_csv(args.out, index=False)
        print(f"wrote {len(df)} predictions to {args.out}")
    else:
        print(df[C.RAW_FEATURES + ["p_unstable", "prediction"]].to_string(index=False))


if __name__ == "__main__":
    main()
