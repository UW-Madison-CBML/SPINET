#!/usr/bin/env python3
"""Sample one chunk of sequences with BioEmu v1.1, inside the GPU job.

Usage: worker.py <chunk.csv> <samples_per_sequence>

For each row it writes ``results/<sequence_id>/`` containing

    query.a3m       single-sequence A3M handed to BioEmu
    metadata.json   the manifest row plus sampling provenance
    status.txt      "success" or "failed: <reason>"
    ensemble/       BioEmu output (topology.pdb, samples.xtc, batch_*.npz)

After BioEmu returns, the ensemble is loaded with MDTraj. This is a real check,
not bookkeeping: BioEmu can exit 0 without writing a usable trajectory, and the
accepted frame count is only knowable here. A sequence that fails the check is
recorded as failed and the job exits non-zero, so HTCondor does not report
success for an empty result.
"""
import csv
import json
import pathlib
import subprocess
import sys
import traceback

BIOEMU_MODEL = "bioemu-v1.1"

chunk = pathlib.Path(sys.argv[1])
n_samples = int(sys.argv[2])

rows = list(csv.DictReader(chunk.open(newline="")))
if not rows:
    raise SystemExit(f"Empty chunk: {chunk}")
if n_samples < 1:
    raise SystemExit(f"Invalid sample count: {n_samples}")

failed = []

for index, row in enumerate(rows, 1):
    sid = row["sequence_id"]
    sequence = row["sequence"]
    base = pathlib.Path("results") / sid
    base.mkdir(parents=True, exist_ok=True)

    # Single-sequence A3M, identical policy for every model. No MSA, so the
    # ensemble reflects the designed sequence alone.
    (base / "query.a3m").write_text(f">query\n{sequence}\n")

    meta = {
        **row,
        "requested_samples": n_samples,
        "bioemu_model": BIOEMU_MODEL,
        "msa_policy": "single_sequence",
    }
    (base / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(f"[{index}/{len(rows)}] SAMPLING {sid} length {len(sequence)}", flush=True)

    try:
        subprocess.run(
            [sys.executable, "-m", "bioemu.sample",
             str(base / "query.a3m"), str(n_samples), str(base / "ensemble"),
             "--model_name", BIOEMU_MODEL],
            check=True,
        )

        import mdtraj as md

        topology = base / "ensemble" / "topology.pdb"
        trajectory = base / "ensemble" / "samples.xtc"
        if not topology.exists() or not trajectory.exists():
            raise RuntimeError(
                "BioEmu exited cleanly but wrote no topology.pdb/samples.xtc")

        traj = md.load_xtc(str(trajectory), top=str(topology))
        if traj.n_frames == 0:
            raise RuntimeError("Ensemble contains no accepted frames")

        meta["accepted_samples"] = traj.n_frames
        (base / "status.txt").write_text("success\n")
        print(f"    accepted {traj.n_frames}/{n_samples} structures", flush=True)

    except Exception as exc:  # one bad sequence must not kill the whole chunk
        failed.append({"id": sid, "error": str(exc)})
        (base / "status.txt").write_text(f"failed: {exc}\n")
        traceback.print_exc()

    # Rewritten after sampling so accepted_samples is present on success.
    (base / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

pathlib.Path("results/run_summary.json").write_text(
    json.dumps({"attempted": len(rows), "failed": failed}, indent=2) + "\n"
)
print(f"Attempted {len(rows)}, failed {len(failed)}", flush=True)

if failed:
    sys.exit(1)
