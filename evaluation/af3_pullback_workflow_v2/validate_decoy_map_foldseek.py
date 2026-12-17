#!/usr/bin/env python3
"""
Validate a Foldseek-based ensemble decoy map.

Checks the stored manifest invariants:
  - unique target domain
  - target domain != decoy domain
  - decoy PDB exists
  - decoy is long enough for target mapping
  - every state qTM-score < cutoff
  - max_target_decoy_tm equals max(state scores)
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--decoy-map", type=Path, required=True)
    p.add_argument("--n-states", type=int, default=5)
    p.add_argument("--tm-cutoff", type=float, default=0.4)
    p.add_argument(
        "--expected-domains",
        type=int,
        default=None,
        help="Optional expected number of target domains.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    with args.decoy_map.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    errors = []
    seen = set()

    for row in rows:
        target = row["target_domain"]
        decoy = row["decoy_domain"]

        if target in seen:
            errors.append(f"{target}: duplicate row")
        seen.add(target)

        if target == decoy:
            errors.append(f"{target}: decoy is same domain")

        decoy_pdb = Path(row["decoy_pdb"])
        if not decoy_pdb.exists():
            errors.append(f"{target}: missing decoy PDB {decoy_pdb}")

        target_len = int(float(row["target_length"]))
        decoy_len = int(float(row["decoy_length"]))
        if decoy_len < target_len:
            errors.append(
                f"{target}: decoy length {decoy_len} < target length {target_len}"
            )

        vals = []
        for k in range(args.n_states):
            key = f"tm_state_{k:02d}"
            try:
                v = float(row[key])
            except Exception:
                errors.append(f"{target}: missing/invalid {key}")
                continue
            vals.append(v)
            if v >= args.tm_cutoff:
                errors.append(
                    f"{target}: {key}={v:.6f} >= {args.tm_cutoff}"
                )

        if vals:
            stored_max = float(row["max_target_decoy_tm"])
            if abs(max(vals) - stored_max) > 1e-6:
                errors.append(
                    f"{target}: stored max {stored_max:.6f} != {max(vals):.6f}"
                )

        if row.get("tm_metric") != "Foldseek qtmscore":
            errors.append(
                f"{target}: tm_metric={row.get('tm_metric')!r}, expected 'Foldseek qtmscore'"
            )

    if args.expected_domains is not None and len(rows) != args.expected_domains:
        errors.append(
            f"row count {len(rows)} != expected {args.expected_domains}"
        )

    print(f"Rows: {len(rows)}")
    print(f"Unique targets: {len(seen)}")
    print(f"Errors: {len(errors)}")

    if errors:
        print("\nValidation errors:")
        for e in errors[:100]:
            print(" -", e)
        if len(errors) > 100:
            print(f" ... plus {len(errors) - 100} more")
        sys.exit(1)

    print("PASS")


if __name__ == "__main__":
    main()
