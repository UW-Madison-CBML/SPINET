#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa

from dynamicmpnn.eval.af3 import AF3RunResult
from dynamicmpnn.eval.aggregation import build_all_af3_results_dataframe
from dynamicmpnn.eval.inputs import parse_structure
from dynamicmpnn.eval.sampling import SampleRecord
from dynamicmpnn.eval.scoring import score_jobs
from dynamicmpnn.eval.templates import TemplateArtifact
from dynamicmpnn.eval.types import AF3JobSpec, AF3ProteinSpec


REQUIRED = {
    "job_name", "domain", "temperature", "method", "design_id", "sequence_id",
    "state_id", "structure_kind", "sequence", "sequence_length",
    "reference_pdb", "query_indices", "template_indices",
}
METRICS = ("tm_score", "lddt", "rmsd", "mean_plddt", "ranking_score")
HIGHER = {"tm_score", "lddt", "mean_plddt", "ranking_score"}


def parse_indices(value):
    return tuple(int(x) for x in json.loads(value))


def detect_chain(pdb_path):
    model = next(PDBParser(QUIET=True).get_structure("ref", pdb_path).get_models())
    chains = [
        str(c.id)
        for c in model.get_chains()
        if any(
            is_aa(r, standard=False) and r.id[0] in {" ", "H_MSE"}
            for r in c.get_residues()
        )
    ]
    if len(chains) != 1:
        raise ValueError(f"{pdb_path}: expected one protein chain, found {chains}")
    return chains[0]


def resolve_reference(references_dir: Path, row) -> Path:
    p = Path(str(row.reference_pdb))
    if p.is_absolute() and p.exists():
        return p

    q = references_dir.parent / p
    if q.exists():
        return q

    q = references_dir / str(row.domain) / p.name
    if q.exists():
        return q

    raise FileNotFoundError(f"Missing reference PDB for {row.domain}: {p}")


def build_template(pdb_path, state_name, query_indices, template_indices):
    chain_id = detect_chain(pdb_path)
    parsed = parse_structure(
        name=state_name,
        pdb_path=pdb_path,
        chain_id=chain_id,
    )
    target = parsed.target_chain
    ca_coords = tuple(
        tuple(float(v) for v in xyz)
        for xyz in target.coords[:, 1, :]
    )
    return TemplateArtifact(
        state_name=state_name,
        structure_kind="decoy",
        pdb_path=pdb_path,
        mmcif_path=pdb_path.with_suffix(".cif"),
        query_indices=query_indices,
        template_indices=template_indices,
        ca_coords=ca_coords,
    )


def reconstruct(manifest, references_dir, af3_output_dir):
    samples = {}
    templates = {}
    jobs = []
    run_results = {}

    for row in manifest.itertuples(index=False):
        sequence_id = str(row.sequence_id)
        sequence = str(row.sequence).strip().upper()
        job_name = str(row.job_name)
        qidx = parse_indices(row.query_indices)
        tidx = parse_indices(row.template_indices)

        if sequence_id not in samples:
            samples[sequence_id] = SampleRecord(
                sequence_id=sequence_id,
                sequence=sequence,
            )
        elif samples[sequence_id].sequence != sequence:
            raise ValueError(f"{sequence_id}: inconsistent sequence")

        state_name = f"{row.domain}__ensemble_decoy"
        key = (state_name, "decoy")

        if key not in templates:
            templates[key] = build_template(
                resolve_reference(references_dir, row),
                state_name,
                qidx,
                tidx,
            )

        protein = AF3ProteinSpec(
            entity_id="A",
            sequence=sequence,
            template_mmcif=templates[key].mmcif_path,
            query_indices=qidx,
            template_indices=tidx,
            use_msa=False,
        )

        output_dir = af3_output_dir / job_name
        jobs.append(
            AF3JobSpec(
                job_name=job_name,
                sequence_id=sequence_id,
                state_name=state_name,
                structure_kind="decoy",
                input_dir=Path("."),
                json_path=Path(f"{job_name}.json"),
                output_dir=output_dir,
                proteins=(protein,),
                model_seeds=(1,),
                predicted_target_chain_id="A",
            )
        )

        if output_dir.exists():
            run_results[job_name] = AF3RunResult(
                job_name, "completed", 0,
                output_dir / "stdout.txt",
                output_dir / "stderr.txt",
                output_dir, None,
            )
        else:
            run_results[job_name] = AF3RunResult(
                job_name, "failed", None,
                output_dir / "stdout.txt",
                output_dir / "stderr.txt",
                output_dir,
                f"Missing AF3 output: {output_dir}",
            )

    return tuple(samples.values()), tuple(jobs), templates, run_results


def summarize(raw):
    keys = ["domain", "temperature", "method", "design_id", "sequence_id", "sequence"]
    rows = []

    for values, group in raw.groupby(keys, dropna=False, sort=True):
        row = dict(zip(keys, values))
        done = group[group.af3_status == "completed"]

        row["af3_status"] = (
            "completed"
            if len(done) == len(group) and len(group) > 0
            else ("failed" if done.empty else "partial")
        )
        row["n_af3_samples"] = len(group)
        row["n_completed_samples"] = len(done)

        for m in METRICS:
            s = pd.to_numeric(done[m], errors="coerce").dropna()
            row[f"{m}_mean"] = s.mean() if len(s) else np.nan
            row[f"{m}_std"] = s.std(ddof=0) if len(s) else np.nan
            row[f"{m}_best"] = (
                (s.max() if m in HIGHER else s.min())
                if len(s) else np.nan
            )
        rows.append(row)

    return pd.DataFrame(rows)



# --- parallel scoring -------------------------------------------------------
# The per-job work is independent, and profiling shows ~2/3 of it is Biopython
# parsing AF3 output mmCIF files. Sharding by domain and running the same
# scoring code in several processes is therefore close to linear, and leaves
# the scoring itself untouched. Shards are cut from the domain order and
# concatenated in that order, so the result is row-for-row what one process
# produces.
def _score_shard(payload):
    shard, references_dir, af3_output_dir = payload
    samples, jobs, templates, run_results = reconstruct(
        shard, references_dir, af3_output_dir
    )
    records = score_jobs(jobs=jobs, templates=templates, run_results=run_results)
    return build_all_af3_results_dataframe(samples=samples, records=records)


def compute_raw(manifest, references_dir, af3_output_dir, workers):
    if workers <= 1:
        return _score_shard((manifest, references_dir, af3_output_dir))
    domains = list(dict.fromkeys(manifest["domain"].astype(str)))
    n = min(workers, len(domains))
    size = (len(domains) + n - 1) // n
    groups = [set(domains[i:i + size]) for i in range(0, len(domains), size)]
    shards = [manifest[manifest["domain"].astype(str).isin(g)] for g in groups]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=n) as pool:
        parts = list(pool.map(
            _score_shard,
            [(s, references_dir, af3_output_dir) for s in shards],
        ))
    return pd.concat(parts, ignore_index=True)


def main():
    p = argparse.ArgumentParser(description="Score decoy-only AF3 pullback jobs.")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--references-dir", type=Path, required=True)
    p.add_argument("--af3-output-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1,
                   help="Score this many domain shards in parallel")
    args = p.parse_args()

    manifest = pd.read_csv(args.manifest, sep="\t")
    missing = REQUIRED - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")
    if manifest.job_name.duplicated().any():
        raise ValueError("Duplicate job_name values found")

    print(f"Manifest jobs: {len(manifest)}")
    print(f"Unique sequences: {manifest.sequence_id.nunique()}")
    print(f"Workers: {args.workers}")

    raw = compute_raw(
        manifest,
        args.references_dir,
        args.af3_output_dir,
        args.workers,
    )

    meta = manifest[
        ["domain", "temperature", "method", "design_id", "sequence_id"]
    ].drop_duplicates()
    raw = raw.merge(
        meta,
        on="sequence_id",
        how="left",
        validate="many_to_one",
    )

    args.out.mkdir(parents=True, exist_ok=True)
    seq_decoy = summarize(raw)

    raw.to_csv(args.out / "all_af3_samples.csv", index=False)
    seq_decoy.to_csv(args.out / "sequence_decoy_summary.csv", index=False)

    print(f"Raw rows: {len(raw)}")
    print(f"Sequence decoy rows: {len(seq_decoy)}")
    print(f"Output: {args.out}")


if __name__ == "__main__":
    main()
