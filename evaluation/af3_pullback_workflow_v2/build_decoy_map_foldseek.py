#!/usr/bin/env python3
"""
Select one ensemble-level decoy per target domain using Foldseek TM-align scores.

This follows the DynamicMPNN decoy-control machinery as closely as practical:
  - Foldseek structural search
  - --alignment-type 1 (TM-align scoring)
  - -e inf
  - -s 9.5
  - -a
  - TM-score threshold < 0.4
  - random decoy choice with a fixed seed

Our single adaptation:
  each mdCATH target domain has five PCA-selected representative states, so ONE
  decoy structure is accepted only if its target-normalized Foldseek TM-score
  (qtmscore) is < cutoff against ALL five states.

Expected input layout:
references_root/
  12asA00/
    12asA00__state_00__target.pdb
    ...
    12asA00__state_04__target.pdb
  ...

Outputs:
  work_dir/structures/                  # flat symlink/copy pool
  work_dir/foldseek_allvsall.tsv       # query,target,alntmscore,qtmscore,ttmscore
  out_csv                              # one selected decoy per target domain
  selected_pdb_dir/                    # optional copied selected PDBs
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

STATE_RE = re.compile(r"^(?P<domain>.+)__state_(?P<state>\d+)__target\.pdb$")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--references-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--selected-pdb-dir", type=Path, default=None)
    p.add_argument("--foldseek", default="foldseek")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tm-cutoff", type=float, default=0.4)
    p.add_argument("--n-states", type=int, default=5)
    p.add_argument(
        "--max-candidates",
        type=int,
        default=0,
        help="Max candidate domains to try per target; 0 = all.",
    )
    p.add_argument(
        "--reuse-foldseek",
        action="store_true",
        help="Reuse work_dir/foldseek_allvsall.tsv if it already exists.",
    )
    p.add_argument(
        "--copy-pool",
        action="store_true",
        help="Copy instead of symlink PCA PDBs into the flat Foldseek pool.",
    )
    return p.parse_args()


def discover_domains(root: Path, n_states: int) -> Dict[str, List[Path]]:
    domains: Dict[str, List[Tuple[int, Path]]] = {}
    for pdb in sorted(root.rglob("*__state_*__target.pdb")):
        m = STATE_RE.match(pdb.name)
        if not m:
            continue
        domain = m.group("domain")
        state = int(m.group("state"))
        domains.setdefault(domain, []).append((state, pdb))

    expected = list(range(n_states))
    complete = {}
    skipped = []
    for domain, pairs in domains.items():
        pairs = sorted(pairs)
        state_ids = [i for i, _ in pairs]
        if state_ids != expected:
            skipped.append((domain, state_ids))
            continue
        complete[domain] = [p for _, p in pairs]

    if skipped:
        print(f"Warning: skipped {len(skipped)} incomplete domains.", file=sys.stderr)
        for d, ids in skipped[:20]:
            print(f"  {d}: states={ids}", file=sys.stderr)

    if not complete:
        raise RuntimeError(
            f"No complete {n_states}-state domains found under {root}"
        )
    return complete


def ca_count(pdb: Path) -> int:
    seen = set()
    with pdb.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            if len(line) < 27 or line[12:16].strip() != "CA":
                continue
            alt = line[16:17]
            if alt not in (" ", "A", "1"):
                continue
            seen.add((line[21:22], line[22:26], line[26:27]))
    return len(seen)


def structure_id(domain: str, state: int) -> str:
    return f"{domain}__state_{state:02d}"


def parse_structure_id(name: str) -> Tuple[str, int]:
    # Foldseek usually reports the input basename; tolerate .pdb suffix.
    name = Path(name).name
    if name.endswith(".pdb"):
        name = name[:-4]
    m = re.match(r"^(?P<domain>.+)__state_(?P<state>\d+)$", name)
    if not m:
        raise ValueError(f"Unrecognized Foldseek structure id: {name}")
    return m.group("domain"), int(m.group("state"))


def ensure_flat_pool(
    domains: Dict[str, List[Path]],
    pool_dir: Path,
    copy_pool: bool,
) -> Dict[str, Path]:
    pool_dir.mkdir(parents=True, exist_ok=True)
    lookup = {}
    for domain, states in domains.items():
        for state_idx, src in enumerate(states):
            sid = structure_id(domain, state_idx)
            dst = pool_dir / f"{sid}.pdb"
            lookup[sid] = dst
            if dst.exists():
                continue
            if copy_pool:
                shutil.copy2(src, dst)
            else:
                try:
                    dst.symlink_to(src.resolve())
                except OSError:
                    shutil.copy2(src, dst)
    return lookup


def run(cmd):
    print("+", " ".join(map(str, cmd)), flush=True)
    proc = subprocess.run(cmd, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(map(str, cmd))}\n"
            f"STDOUT:\n{proc.stdout[-4000:]}\n"
            f"STDERR:\n{proc.stderr[-4000:]}"
        )
    return proc


def build_foldseek_allvsall(
    foldseek: str,
    pool_dir: Path,
    work_dir: Path,
    threads: int,
) -> Path:
    """
    Mirrors DynamicMPNN's Foldseek settings:
      createdb
      search --alignment-type 1 -e inf --max-seqs 10000 -s 9.5 -a
      convertalis query,target,alntmscore,qtmscore,ttmscore
    """
    db = work_dir / "pca_db"
    result_db = work_dir / "pca_result"
    tmp_dir = work_dir / "tmp"
    out_tsv = work_dir / "foldseek_allvsall.tsv"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    run([
        foldseek, "createdb",
        str(pool_dir), str(db),
        "--threads", str(threads),
    ])

    run([
        foldseek, "search",
        str(db), str(db), str(result_db), str(tmp_dir),
        "--alignment-type", "1",
        "-e", "inf",
        "--max-seqs", "10000",
        "-s", "9.5",
        "-a",
        "--threads", str(threads),
    ])

    run([
        foldseek, "convertalis",
        str(db), str(db), str(result_db), str(out_tsv),
        "--format-output",
        "query,target,alntmscore,qtmscore,ttmscore",
        "--threads", str(threads),
    ])

    return out_tsv


def load_scores(tsv: Path):
    """
    Return scores[(query_sid, target_sid)] = {
      alntmscore, qtmscore, ttmscore
    }

    For our decoy criterion:
      query = PCA target state
      target = candidate decoy
      qtmscore = score normalized by the PCA target/query length
    """
    scores = {}
    with tsv.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if len(row) < 5:
                continue
            q, t = row[0], row[1]
            # Normalize to basename-like IDs if Foldseek emits paths.
            q = Path(q).stem
            t = Path(t).stem
            try:
                scores[(q, t)] = {
                    "alntmscore": float(row[2]),
                    "qtmscore": float(row[3]),
                    "ttmscore": float(row[4]),
                }
            except ValueError:
                continue
    if not scores:
        raise RuntimeError(f"No Foldseek scores parsed from {tsv}")
    return scores


def main():
    args = parse_args()

    exe = shutil.which(args.foldseek) if "/" not in args.foldseek else args.foldseek
    if exe is None or not Path(exe).exists():
        raise FileNotFoundError(
            f"Foldseek executable not found: {args.foldseek}\n"
            "Pass --foldseek /path/to/foldseek"
        )
    exe = str(exe)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    pool_dir = args.work_dir / "structures"

    domains = discover_domains(args.references_root, args.n_states)
    domain_names = sorted(domains)
    print(f"Complete target domains: {len(domain_names)}")

    # Precompute lengths for later DynamicMPNN-style template-index compatibility.
    lengths = {
        domain: [ca_count(p) for p in states]
        for domain, states in domains.items()
    }

    pool_lookup = ensure_flat_pool(domains, pool_dir, args.copy_pool)
    print(f"Foldseek structure pool: {len(pool_lookup)} PDBs")

    allvsall = args.work_dir / "foldseek_allvsall.tsv"
    if args.reuse_foldseek and allvsall.exists():
        print(f"Reusing existing Foldseek scores: {allvsall}")
    else:
        allvsall = build_foldseek_allvsall(
            exe, pool_dir, args.work_dir, args.threads
        )

    scores = load_scores(allvsall)
    print(f"Parsed directed structure pairs: {len(scores)}")

    if args.selected_pdb_dir is not None:
        args.selected_pdb_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    failures = []

    for i, target_domain in enumerate(domain_names, 1):
        # Stable per-domain seed: reproducible even if loop/resume behavior changes.
        local_seed = args.seed + sum(
            (j + 1) * ord(c) for j, c in enumerate(target_domain)
        )
        rng = random.Random(local_seed)

        target_sids = [
            structure_id(target_domain, k)
            for k in range(args.n_states)
        ]
        target_len = max(lengths[target_domain])

        candidates = [d for d in domain_names if d != target_domain]
        rng.shuffle(candidates)
        if args.max_candidates > 0:
            candidates = candidates[:args.max_candidates]

        found = None
        candidate_domains_tried = 0

        for decoy_domain in candidates:
            candidate_domains_tried += 1
            state_order = list(range(args.n_states))
            rng.shuffle(state_order)

            for decoy_state in state_order:
                decoy_sid = structure_id(decoy_domain, decoy_state)
                decoy_len = lengths[decoy_domain][decoy_state]

                # DynamicMPNN's decoy preparation reuses the target template
                # indices, so the decoy must be long enough to provide them.
                if decoy_len < target_len:
                    continue

                tms = []
                complete = True
                for target_sid in target_sids:
                    rec = scores.get((target_sid, decoy_sid))
                    if rec is None:
                        complete = False
                        break
                    tm = rec["qtmscore"]
                    tms.append(tm)
                    if tm >= args.tm_cutoff:
                        complete = False
                        break

                if not complete or len(tms) != args.n_states:
                    continue

                src_decoy = pool_lookup[decoy_sid]
                if args.selected_pdb_dir is not None:
                    dst = (
                        args.selected_pdb_dir
                        / f"{target_domain}__decoy__{decoy_domain}__state_{decoy_state:02d}.pdb"
                    )
                    shutil.copy2(src_decoy.resolve(), dst)
                    decoy_path = dst.resolve()
                else:
                    decoy_path = src_decoy.resolve()

                found = {
                    "target_domain": target_domain,
                    "decoy_domain": decoy_domain,
                    "decoy_state": f"state_{decoy_state:02d}",
                    "decoy_pdb": str(decoy_path),
                    "target_length": target_len,
                    "decoy_length": decoy_len,
                    **{
                        f"tm_state_{k:02d}": f"{tm:.6f}"
                        for k, tm in enumerate(tms)
                    },
                    "max_target_decoy_tm": f"{max(tms):.6f}",
                    "n_candidate_domains_tried": candidate_domains_tried,
                    "seed": args.seed,
                    "tm_cutoff": args.tm_cutoff,
                    "tm_metric": "Foldseek qtmscore",
                    "foldseek_alignment_type": 1,
                }
                break

            if found is not None:
                break

        if found is None:
            failures.append(target_domain)
            print(f"[{i}/{len(domain_names)}] FAILED {target_domain}")
        else:
            rows.append(found)
            print(
                f"[{i}/{len(domain_names)}] {target_domain} -> "
                f"{found['decoy_domain']}/{found['decoy_state']} "
                f"max qTM={float(found['max_target_decoy_tm']):.3f} "
                f"tries={candidate_domains_tried}"
            )

    fields = [
        "target_domain",
        "decoy_domain",
        "decoy_state",
        "decoy_pdb",
        "target_length",
        "decoy_length",
    ]
    fields += [f"tm_state_{k:02d}" for k in range(args.n_states)]
    fields += [
        "max_target_decoy_tm",
        "n_candidate_domains_tried",
        "seed",
        "tm_cutoff",
        "tm_metric",
        "foldseek_alignment_type",
    ]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["target_domain"]))

    print()
    print(f"Selected: {len(rows)}")
    print(f"Failures: {len(failures)}")
    print(f"Manifest: {args.out}")
    print(f"Foldseek scores: {allvsall}")

    if failures:
        failure_path = args.out.with_name(args.out.stem + "_failures.txt")
        failure_path.write_text("\n".join(failures) + "\n", encoding="utf-8")
        print(f"Failure list: {failure_path}")
        sys.exit(2)


if __name__ == "__main__":
    main()
