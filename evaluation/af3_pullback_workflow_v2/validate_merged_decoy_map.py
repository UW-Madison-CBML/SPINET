#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--decoy-map",type=Path,required=True)
    p.add_argument("--n-states",type=int,default=5)
    p.add_argument("--tm-cutoff",type=float,default=0.4)
    p.add_argument("--expected-domains",type=int,default=None)
    a=p.parse_args()

    with a.decoy_map.open(newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))

    errors=[]; seen=set()
    for row in rows:
        t=row["target_domain"]; d=row["decoy_domain"]
        if t in seen: errors.append(f"{t}: duplicate row")
        seen.add(t)
        if t==d: errors.append(f"{t}: target==decoy")
        if not Path(row["decoy_pdb"]).exists():
            errors.append(f"{t}: missing PDB {row['decoy_pdb']}")
        try:
            if int(float(row["decoy_length"])) < int(float(row["target_length"])):
                errors.append(f"{t}: decoy shorter than target")
        except:
            errors.append(f"{t}: invalid lengths")
        vals=[]
        for k in range(a.n_states):
            key=f"tm_state_{k:02d}"
            try: v=float(row[key])
            except: errors.append(f"{t}: invalid {key}"); continue
            vals.append(v)
            if v >= a.tm_cutoff: errors.append(f"{t}: {key}={v:.6f} >= {a.tm_cutoff}")
        if vals:
            try:
                if abs(max(vals)-float(row["max_target_decoy_tm"]))>1e-6:
                    errors.append(f"{t}: max TM mismatch")
            except:
                errors.append(f"{t}: invalid max_target_decoy_tm")
    if a.expected_domains is not None and len(rows)!=a.expected_domains:
        errors.append(f"row count {len(rows)} != expected {a.expected_domains}")

    print(f"Rows: {len(rows)}")
    print(f"Unique target domains: {len(seen)}")
    print(f"Errors: {len(errors)}")
    if errors:
        for e in errors[:100]: print(" -",e)
        sys.exit(1)
    print("PASS")

if __name__=="__main__":
    main()
