#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


METRICS = ("tm_score", "lddt", "rmsd", "mean_plddt", "ranking_score")


def safe_ratio(a, b):
    a = pd.to_numeric(a, errors="coerce")
    b = pd.to_numeric(b, errors="coerce")
    return a / b.where(b != 0)


def main():
    p = argparse.ArgumentParser(
        description="Join existing target sequence-state scores to one decoy score per sequence."
    )
    p.add_argument("--target-sequence-state", type=Path, required=True)
    p.add_argument("--decoy-sequence-summary", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    target = pd.read_csv(args.target_sequence_state)
    decoy = pd.read_csv(args.decoy_sequence_summary)

    keys = ["domain", "temperature", "method", "design_id", "sequence_id", "sequence"]

    missing_t = set(keys) - set(target.columns)
    missing_d = set(keys) - set(decoy.columns)
    if missing_t:
        raise ValueError(f"Target summary missing columns: {sorted(missing_t)}")
    if missing_d:
        raise ValueError(f"Decoy summary missing columns: {sorted(missing_d)}")

    if decoy.duplicated(subset=keys).any():
        raise ValueError("Decoy summary has duplicate sequence rows")

    keep = keys + ["af3_status"] + [f"{m}_mean" for m in METRICS]
    decoy = decoy[keep].copy()
    decoy = decoy.rename(columns={
        "af3_status": "decoy_af3_status",
        **{f"{m}_mean": f"{m}_decoy_mean" for m in METRICS},
    })

    merged = target.merge(
        decoy,
        on=keys,
        how="inner",
        validate="many_to_one",
    )

    for m in METRICS:
        target_col = f"{m}_mean"
        decoy_col = f"{m}_decoy_mean"
        if target_col not in merged.columns:
            raise ValueError(f"Target summary missing {target_col}")
        merged[f"{m}_decoy_normalized"] = safe_ratio(
            merged[target_col],
            merged[decoy_col],
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.out, index=False)

    print(f"Target sequence-state rows: {len(target)}")
    print(f"Decoy sequence rows: {len(decoy)}")
    print(f"Merged rows: {len(merged)}")
    print(f"Domains: {merged['domain'].nunique()}")
    print(f"Output: {args.out}")


if __name__ == "__main__":
    main()
