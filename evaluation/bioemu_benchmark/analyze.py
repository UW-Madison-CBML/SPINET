#!/usr/bin/env python3
"""Turn downloaded BioEmu archives into per-ensemble metrics and
candidate-vs-native comparisons. CPU only; no GPU and no BioEmu install needed.

Each ``batch_*.tar.gz`` is read in place. Per-sequence vectors are cached under
``<out>/per_sequence`` so re-running is cheap, and the cache records the analysis
settings so results computed with different settings are never mixed.

Stages
------
``--stage all`` (the default) does everything in one process, as before. The DAG
splits it so no single job has to receive every archive:

``--stage ensembles``  archives -> per-sequence cache, ensemble_summary.csv,
                       failures.csv, label_audit.csv. One job per shard.
``--stage compare``    ``--shards`` (the --out of each ensembles job) -> merged
                       per-sequence cache and every CSV. Reads no archives.

Both paths produce the same files.

Model labels
------------
The model label decides which ensembles are compared with which, so it has to be
right. The label stored in an archive is whatever ``--model`` was passed when the
run was prepared, and a typo there is invisible afterwards: two runs silently
collapse into one model, one model disappears from the comparison, and the
surviving model's scores shift. No output looks wrong.

``--model-map`` (default ``model_sources.csv`` beside this script) maps each run
folder to its model and is authoritative. Stored labels are cross-checked
against it, disagreements are relabelled and written to ``label_conflicts.csv``,
and ``label_audit.csv`` reports what each run folder contributed. Without a map,
a model label reached from two different run folders is a fatal error rather
than a silent merge.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path

import mdtraj as md
import numpy as np

HERE = Path(__file__).resolve().parent

COMPARISON_METRICS = (
    "contact_mae", "contact_rmse", "longrange_contact_mae",
    "rg_mean_abs_difference_nm", "rmsf_mae_nm",
)
LONG_RANGE_SEPARATION = 12


def pairs_for(n: int, separation: int = 4) -> np.ndarray:
    return np.array([(i, j) for i in range(n) for j in range(i + separation, n)],
                    dtype=np.int32).reshape(-1, 2)


def analyze_ensemble(topo, xtc, cutoff, sep, pair_rmsd_n):
    traj = md.load_xtc(str(xtc), top=str(topo))
    ca_idx = traj.topology.select("name CA")
    if len(ca_idx) != traj.n_residues:
        raise ValueError(
            f"Expected exactly one CA/residue: {len(ca_idx)} vs {traj.n_residues}")
    ca = traj.atom_slice(ca_idx)
    n_frames, n_res = ca.n_frames, ca.n_atoms
    if n_frames == 0:
        raise ValueError("No accepted samples")
    xyz = ca.xyz  # nm

    rg = np.sqrt(np.mean(np.sum((xyz - xyz.mean(axis=1, keepdims=True)) ** 2, axis=2), axis=1))

    # Align every frame to a common reference. BioEmu samples are independent
    # draws, so frame 0 is an arbitrary reference, not a trajectory start.
    aligned = ca[:]
    aligned.superpose(aligned, frame=0)
    coords = aligned.xyz
    mean_xyz = coords.mean(axis=0)
    rmsf = np.sqrt(np.mean(np.sum((coords - mean_xyz[None]) ** 2, axis=2), axis=0))

    # Pairwise RMSD over up to --pair-rmsd-n evenly spaced conformations (nm).
    k = min(n_frames, pair_rmsd_n)
    subset = ca[np.unique(np.linspace(0, n_frames - 1, k, dtype=int))]
    rmsds = [md.rmsd(subset[i + 1:], subset, i) for i in range(len(subset) - 1)]
    pairwise = np.concatenate(rmsds) if rmsds else np.array([], dtype=float)

    # Contact probability over Ca pairs at least `sep` apart in sequence. No PBC.
    pairs = pairs_for(n_res, sep)
    hits = np.zeros(len(pairs), dtype=np.int64)
    # Chunked over frames and pairs to bound peak memory on long chains.
    for start in range(0, n_frames, 16):
        block = xyz[start:start + 16]
        for pstart in range(0, len(pairs), 12000):
            pp = pairs[pstart:pstart + 12000]
            d2 = np.sum((block[:, pp[:, 0], :] - block[:, pp[:, 1], :]) ** 2, axis=-1)
            hits[pstart:pstart + len(pp)] += np.count_nonzero(d2 < cutoff ** 2, axis=0)
    probabilities = (hits / n_frames).astype(np.float32)

    long_range = (pairs[:, 1] - pairs[:, 0]) >= LONG_RANGE_SEPARATION
    stats = {
        "accepted_samples": n_frames, "n_residues": n_res,
        "rg_mean_nm": float(rg.mean()), "rg_std_nm": float(rg.std()),
        "rg_median_nm": float(np.median(rg)),
        "rmsf_mean_nm": float(rmsf.mean()),
        "pairwise_ca_rmsd_median_nm": float(np.median(pairwise)) if len(pairwise) else None,
        "contact_probability_mean": float(probabilities.mean()) if len(probabilities) else None,
        "contact_fraction_longrange": float(probabilities[long_range].mean()) if np.any(long_range) else None,
    }
    vectors = {"rg_nm": rg.astype(np.float32), "rmsf_nm": rmsf.astype(np.float32),
               "pairs": pairs, "contact_probability": probabilities}
    return stats, vectors


def load_model_map(path):
    """run_folder -> (model, label). Returns None when no map is in use."""
    if path is None or not Path(path).is_file():
        return None
    path = Path(path)
    by_folder, by_model = {}, {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            folder = (row.get("run_folder") or "").strip()
            model = (row.get("model") or "").strip()
            if not folder or not model:
                continue
            if folder in by_folder:
                raise SystemExit(f"{path}: run_folder {folder!r} listed twice")
            if model in by_model:
                raise SystemExit(
                    f"{path}: model {model!r} is claimed by both "
                    f"{by_model[model]!r} and {folder!r}. One model label must "
                    f"come from exactly one run folder.")
            by_folder[folder] = (model, (row.get("label") or model).strip())
            by_model[model] = folder
    if not by_folder:
        raise SystemExit(f"{path}: no usable rows")
    return by_folder


def run_folder_of(archive: Path, root: Path):
    """Top-level directory under --archive-dir, which is the run folder."""
    parts = archive.resolve().relative_to(root.resolve()).parts
    return parts[0] if len(parts) > 1 else None


def read_one_archive(archive, out, args, model_map, conflicts):
    entries = []
    folder = run_folder_of(archive, Path(args.archive_dir))
    expected = model_map.get(folder) if (model_map and folder) else None

    with tarfile.open(archive, "r:gz") as tf:
        names = {m.name: m for m in tf.getmembers() if m.isfile()}
        for mname in sorted(n for n in names if n.endswith("/metadata.json")):
            prefix = mname.rsplit("/", 1)[0]
            needed = [prefix + "/ensemble/topology.pdb",
                      prefix + "/ensemble/samples.xtc"]
            try:
                meta = json.load(tf.extractfile(names[mname]))
                # worker.py writes "success" only after loading the ensemble;
                # anything else is a failed sample, even if files were written.
                status_name = prefix + "/status.txt"
                if status_name in names:
                    status = tf.extractfile(names[status_name]).read().decode().strip()
                    if status != "success":
                        raise ValueError(f"worker status: {status}")
                if any(n not in names for n in needed):
                    raise ValueError("Missing PDB or XTC")

                sid = meta["sequence_id"]
                stored_model = meta.get("model", "")
                model = stored_model
                if expected is not None:
                    model = expected[0]
                    if stored_model != model:
                        # Relabel, and keep the ID consistent with the label so
                        # downstream joins and cache filenames do not disagree.
                        if sid.startswith(f"{stored_model}__"):
                            sid = f"{model}__" + sid[len(stored_model) + 2:]
                        conflicts.append({
                            "run_folder": folder, "archive": str(archive),
                            "metadata_model": stored_model, "mapped_model": model,
                            "original_sequence_id": meta["sequence_id"],
                            "sequence_id": sid,
                        })

                path = out / "per_sequence" / f"{sid}.npz"
                info_path = out / "per_sequence" / f"{sid}.json"
                settings = {"cutoff": args.cutoff,
                            "sequence_separation": args.sequence_separation,
                            "pair_rmsd_n": args.pair_rmsd_n}
                if path.exists() and info_path.exists():
                    cached = json.loads(info_path.read_text())
                    if cached.get("settings") != settings:
                        raise ValueError("Existing result uses different analysis "
                                         "settings; use a new --out directory")
                    record = cached["record"]
                    # Caches written by earlier versions predate these columns.
                    record.setdefault("metadata_model", stored_model)
                    record["run_folder"] = folder or ""
                    record["model"] = model
                    # Recomputed, never taken from the cache: the stored value is
                    # relative to whatever directory wrote it, so a cache that is
                    # moved or reused from another --out would point nowhere.
                    record["vector_path"] = str(path)
                    # The archive this entry was read from now, not the one
                    # that first wrote the cache.
                    record["archive"] = str(archive)
                    entries.append(record)
                    print(f"CACHED {sid}", flush=True)
                    continue

                with tempfile.TemporaryDirectory() as tmp:
                    p = Path(tmp)
                    for name, dest in zip(needed, ("top.pdb", "samples.xtc")):
                        with (p / dest).open("wb") as fh:
                            src = tf.extractfile(names[name])
                            assert src is not None
                            shutil.copyfileobj(src, fh)
                    stats, vectors = analyze_ensemble(
                        p / "top.pdb", p / "samples.xtc",
                        args.cutoff, args.sequence_separation, args.pair_rmsd_n)

                np.savez_compressed(path, **vectors)
                record = {
                    "sequence_id": sid, "sequence": meta.get("sequence", ""),
                    "model": model, "domain": meta.get("domain", ""),
                    "design_id": meta.get("design_id", ""),
                    "requested_samples": meta.get("requested_samples", ""),
                    "run_folder": folder or "", "metadata_model": stored_model,
                    **stats, "archive": str(archive), "vector_path": str(path),
                }
                info_path.write_text(
                    json.dumps({"record": record, "settings": settings}, indent=2))
                entries.append(record)
                print(f"OK {sid}: {stats['accepted_samples']} samples, "
                      f"{stats['n_residues']} residues", flush=True)
            except Exception as ex:  # one bad ensemble must not stop the run
                entries.append({"archive": str(archive), "run_folder": folder or "",
                                "sequence_id": prefix.split("/")[-1], "error": repr(ex)})
                print(f"ERROR {archive.name} {prefix}: {ex}", flush=True)
    return entries


def csv_write(path: Path, records) -> None:
    if not records:
        return
    fields = sorted(set().union(*(r.keys() for r in records)))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)


def compare(rows, out: Path) -> None:
    """Compare each design ensemble with the native-sequence ensemble of the
    same domain. Exactly one native reference per domain is required."""
    groups = defaultdict(list)
    for r in rows:
        if not r.get("error") and r.get("domain"):
            groups[r["domain"]].append(r)

    records = []
    for domain, models in sorted(groups.items()):
        refs = [r for r in models if r.get("model") == "native"]
        if len(refs) != 1:
            print(f"SKIP comparison {domain}: found {len(refs)} native references")
            continue
        ref = refs[0]
        with np.load(ref["vector_path"]) as f:
            refpairs, refp, refrmsf = f["pairs"], f["contact_probability"], f["rmsf_nm"]
        for r in models:
            if r is ref:
                continue
            with np.load(r["vector_path"]) as f:
                pairs, p, rmsf = f["pairs"], f["contact_probability"], f["rmsf_nm"]
            if len(p) != len(refp) or not np.array_equal(pairs, refpairs):
                records.append({"domain": domain, "model": r["model"],
                                "sequence_id": r["sequence_id"],
                                "error": "mismatched residue index/pair set"})
                continue
            delta = p - refp
            long_range = (pairs[:, 1] - pairs[:, 0]) >= LONG_RANGE_SEPARATION
            records.append({
                "domain": domain, "model": r["model"],
                "design_id": r.get("design_id", ""), "sequence_id": r["sequence_id"],
                "run_folder": r.get("run_folder", ""),
                "candidate_samples": r["accepted_samples"],
                "native_samples": ref["accepted_samples"],
                "contact_mae": float(np.abs(delta).mean()),
                "contact_rmse": float(np.sqrt(np.mean(delta ** 2))),
                "longrange_contact_mae": float(np.abs(delta[long_range]).mean()) if np.any(long_range) else None,
                "rg_mean_abs_difference_nm": float(abs(r["rg_mean_nm"] - ref["rg_mean_nm"])),
                "rg_mean_signed_difference_nm": float(r["rg_mean_nm"] - ref["rg_mean_nm"]),
                "rmsf_mae_nm": float(np.abs(rmsf - refrmsf).mean()),
            })
    csv_write(out / "candidate_vs_native.csv", records)

    valid = [r for r in records if not r.get("error")]
    grouping = defaultdict(list)
    for r in valid:
        grouping[(r["domain"], r["model"])].append(r)
    per_domain = []
    for (domain, model), rr in sorted(grouping.items()):
        per_domain.append({
            "domain": domain, "model": model, "n_candidates": len(rr),
            **{k + "_candidate_mean": float(np.mean([x[k] for x in rr]))
               for k in COMPARISON_METRICS if all(x.get(k) is not None for x in rr)},
        })
    csv_write(out / "domain_model_summary.csv", per_domain)

    by_model = defaultdict(list)
    for r in per_domain:
        by_model[r["model"]].append(r)
    summary = []
    for model, rr in sorted(by_model.items()):
        fields = [k for k in rr[0] if k.endswith("_candidate_mean")]
        summary.append({"model": model, "n_domains": len(rr),
                        **{k + "_domain_mean": float(np.mean([x[k] for x in rr]))
                           for k in fields}})
    csv_write(out / "model_summary.csv", summary)
    print(f"Wrote {len(records)} candidate comparisons, "
          f"{len(per_domain)} domain-model summaries")


def settings_of(args) -> dict:
    return {"cutoff": args.cutoff, "sequence_separation": args.sequence_separation,
            "pair_rmsd_n": args.pair_rmsd_n}


def csv_read(path: Path) -> list:
    if not path.is_file():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def check_unique_sequences(records) -> None:
    """One sequence_id must come from one archive. A duplicate (a retried job
    whose earlier archive was kept, or the same run copied twice) would give a
    domain two native references, which compare() skips without failing, or
    count a design candidate twice."""
    where = defaultdict(list)
    for r in records:
        if not r.get("error") and r.get("sequence_id"):
            where[r["sequence_id"]].append(r.get("archive", "?"))
    dupes = {sid: a for sid, a in where.items() if len(a) > 1}
    if dupes:
        lines = [f"  {sid}: {', '.join(a)}" for sid, a in sorted(dupes.items())[:20]]
        raise SystemExit(f"{len(dupes)} sequence IDs appear in more than one "
                         "archive:\n" + "\n".join(lines)
                         + "\nRemove the stale archives and re-run.")


def run_ensembles(args, out, model_map):
    """Archives under --archive-dir -> records, audit rows, conflicts."""
    root = args.archive_dir
    archives = sorted(root.rglob("batch_*.tar.gz"))
    if not archives:
        raise SystemExit(f"No batch_*.tar.gz files under {root}")

    folders = sorted({run_folder_of(a, root) or "" for a in archives})
    if model_map is not None:
        unmapped = [f for f in folders if f and f not in model_map]
        if unmapped and not args.allow_unmapped_runs:
            raise SystemExit(
                f"These run folders are not listed in {args.model_map}:\n  "
                + "\n  ".join(unmapped)
                + "\nAdd them to the map, remove them from --archive-dir, "
                  "or pass --allow-unmapped-runs.")
        print(f"Model map: {args.model_map} ({len(model_map)} runs)")
    else:
        print("WARNING: no --model-map; trusting the model field inside each "
              "metadata.json. Mislabelled runs will merge silently.")

    print(f"Found {len(archives)} archives in {len([f for f in folders if f])} run folders")
    records, conflicts = [], []
    for i, f in enumerate(archives, 1):
        print(f"[{i}/{len(archives)}] {f}", flush=True)
        try:
            records.extend(read_one_archive(f, out, args, model_map, conflicts))
        except Exception as ex:
            records.append({"archive": str(f), "error": repr(ex)})
            print(f"FAILED archive {f}: {ex}", flush=True)

    audit = []
    for f in folders:
        if not f:
            continue
        rows_here = [r for r in records if r.get("run_folder") == f]
        audit.append({
            "run_folder": f,
            "mapped_model": model_map[f][0] if (model_map and f in model_map) else "",
            "n_archives": sum(1 for a in archives if run_folder_of(a, root) == f),
            "n_ensembles": sum(1 for r in rows_here if not r.get("error")),
            "n_errors": sum(1 for r in rows_here if r.get("error")),
            "metadata_models": "|".join(sorted({r.get("metadata_model", "")
                                                for r in rows_here if not r.get("error")})),
        })
    return records, audit, conflicts


def gather_shards(args, out, model_map):
    """--shards (each the --out of an ensembles job) -> records, audit rows,
    conflicts, with every per-sequence file copied into <out>/per_sequence."""
    settings = settings_of(args)
    records, audit, conflicts = [], [], []
    for shard in args.shards:
        if not (shard / "per_sequence").is_dir():
            raise SystemExit(f"{shard}: not an ensembles-stage output (no per_sequence/)")
        for info in sorted((shard / "per_sequence").glob("*.json")):
            cached = json.loads(info.read_text())
            if cached.get("settings") != settings:
                raise SystemExit(f"{info}: computed with {cached.get('settings')}, "
                                 f"not {settings}")
            record = cached["record"]
            vectors = info.with_suffix(".npz")
            dest = out / "per_sequence" / vectors.name
            shutil.copy2(vectors, dest)
            shutil.copy2(info, dest.with_suffix(".json"))
            record["vector_path"] = str(dest)
            folder = record.get("run_folder", "")
            if model_map and folder in model_map:
                record["model"] = model_map[folder][0]
            records.append(record)
        records.extend(csv_read(shard / "failures.csv"))
        audit.extend(csv_read(shard / "label_audit.csv"))
        conflicts.extend(csv_read(shard / "label_conflicts.csv"))
    # One audit row per run folder, as --stage all writes it, however many
    # shards the folder was split across.
    merged = {}
    for row in audit:
        m = merged.setdefault(row["run_folder"], {
            "run_folder": row["run_folder"], "mapped_model": row.get("mapped_model", ""),
            "n_archives": 0, "n_ensembles": 0, "n_errors": 0, "metadata_models": set()})
        for k in ("n_archives", "n_ensembles", "n_errors"):
            m[k] += int(row.get(k) or 0)
        m["metadata_models"].update(x for x in (row.get("metadata_models") or "").split("|") if x)
    audit = [{**m, "metadata_models": "|".join(sorted(m["metadata_models"]))}
             for _, m in sorted(merged.items())]
    print(f"Gathered {sum(1 for r in records if not r.get('error'))} ensembles and "
          f"{sum(1 for r in records if r.get('error'))} failures from "
          f"{len(args.shards)} shards")
    return records, audit, conflicts


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=("all", "ensembles", "compare"), default="all")
    p.add_argument("--archive-dir", type=Path,
                   help="Directory holding one subdirectory per run, "
                        "each with batch_*.tar.gz (stages all and ensembles)")
    p.add_argument("--shards", nargs="+", type=Path, default=[],
                   help="Output directories of --stage ensembles jobs (stage compare)")
    p.add_argument("--out", default=Path("analysis"), type=Path)
    p.add_argument("--cutoff", type=float, default=0.8, help="Ca contact cutoff in nm")
    p.add_argument("--sequence-separation", type=int, default=4)
    p.add_argument("--pair-rmsd-n", type=int, default=500,
                   help="Conformations used for the pairwise-RMSD summary. "
                        "Published results used 500.")
    p.add_argument("--model-map", default=str(HERE / "model_sources.csv"),
                   help="CSV mapping run_folder to model. Pass an empty string "
                        "to trust metadata.json instead (not recommended).")
    p.add_argument("--allow-unmapped-runs", action="store_true",
                   help="Process run folders absent from --model-map instead of "
                        "failing. Off by default so stray pilot runs cannot "
                        "quietly enter a comparison.")
    args = p.parse_args()
    if args.stage == "compare":
        if not args.shards:
            p.error("--stage compare needs --shards")
    elif args.archive_dir is None:
        p.error(f"--stage {args.stage} needs --archive-dir")

    out = args.out
    (out / "per_sequence").mkdir(parents=True, exist_ok=True)
    model_map = load_model_map(args.model_map or None)

    if args.stage == "compare":
        records, audit, conflicts = gather_shards(args, out, model_map)
    else:
        records, audit, conflicts = run_ensembles(args, out, model_map)

    # A model label reached from two different run folders means two separate
    # experiments would be averaged together. Never continue past that.
    seen = defaultdict(set)
    for r in records:
        if r.get("model") and r.get("run_folder"):
            seen[r["model"]].add(r["run_folder"])
    collisions = {m: sorted(v) for m, v in seen.items() if len(v) > 1}
    if collisions:
        lines = [f"  {m}: {', '.join(v)}" for m, v in sorted(collisions.items())]
        raise SystemExit(
            "Model labels reached from more than one run folder:\n"
            + "\n".join(lines)
            + "\nThese ensembles would be averaged together. Fix the run folders "
              "or give each one its own model in --model-map.")
    check_unique_sequences(records)

    csv_write(out / "label_audit.csv", audit)
    if conflicts:
        csv_write(out / "label_conflicts.csv", conflicts)
        by_folder = defaultdict(int)
        for c in conflicts:
            by_folder[(c["run_folder"], c["metadata_model"], c["mapped_model"])] += 1
        print("\nRELABELLED (metadata disagreed with the model map):")
        for (folder, was, now), n in sorted(by_folder.items()):
            print(f"  {folder}: {n} ensembles  {was!r} -> {now!r}")
        print(f"  details in {out / 'label_conflicts.csv'}\n")

    csv_write(out / "ensemble_summary.csv", records)
    csv_write(out / "failures.csv", [r for r in records if r.get("error")])
    if args.stage != "ensembles":
        compare(records, out)
    print("Done. Output:", out.resolve())


if __name__ == "__main__":
    main()
