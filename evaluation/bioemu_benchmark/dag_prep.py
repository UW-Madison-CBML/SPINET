#!/usr/bin/env python3
# Generated using Claude
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE / "dag_scripts"
SAFE_ID = re.compile(r"[A-Za-z0-9_.-]+")

DEFAULT_GPU_IMAGE = ("pelican://chtc.wisc.edu/researchdrive/dbhaskar3/CHTC/"
                     "sheaf_protein_dynamics/bioemu1_haiku015.sif")
DEFAULT_CPU_IMAGE = "docker://python:3.11-slim"

ANALYSIS_ARGS = "--cutoff {cutoff} --sequence-separation {sep} --pair-rmsd-n {pair_rmsd_n}"

NOOP_SUB = """# NOOP node placeholder: DAGMan never submits this, it only runs the POST script.
universe = local
executable = /bin/true
queue
"""

SHARD_SUB = """# CPU job: analyze.py --stage ensembles for one shard. $(shard) comes from VARS.
universe = vanilla
initialdir = {ws}/shards/$(shard)

executable = {ws}/scripts/analyze_shard.sh
arguments = {analysis_args}
transfer_input_files = {ws}/scripts/cpu_env.sh,{ws}/scripts/analysis_requirements.txt,{ws}/scripts/analyze.py,{ws}/model_sources.csv,in

container_image = {cpu_image}

request_cpus = 1
request_memory = {cpu_memory}
request_disk = {cpu_disk}

should_transfer_files = YES
when_to_transfer_output = ON_EXIT
transfer_output_files = shard_out.tar.gz
# Named after the shard so the merge job can take every shard's result at once.
transfer_output_remaps = "shard_out.tar.gz=shard_$(shard).tar.gz"

log = job_$(Cluster).log
output = job_$(Cluster).out
error = job_$(Cluster).err

queue
"""

MERGE_SUB = """# CPU job: analyze.py --stage compare over every shard.
universe = vanilla
initialdir = {ws}/analysis

executable = {ws}/scripts/merge.sh
arguments = {analysis_args}
transfer_input_files = {ws}/scripts/cpu_env.sh,{ws}/scripts/analysis_requirements.txt,{ws}/scripts/analyze.py,{ws}/model_sources.csv,{shard_inputs}

container_image = {cpu_image}

request_cpus = 1
request_memory = {cpu_memory}
request_disk = {cpu_disk}

should_transfer_files = YES
when_to_transfer_output = ON_EXIT
transfer_output_files = analysis.tar.gz

log = job_$(Cluster).log
output = job_$(Cluster).out
error = job_$(Cluster).err

queue
"""

REPORT_SUB = """# CPU job: execute benchmark.ipynb against the merged analysis.
universe = vanilla
initialdir = {ws}/report

executable = {ws}/scripts/report.sh
transfer_input_files = {ws}/scripts/cpu_env.sh,{ws}/scripts/report_requirements.txt,{ws}/scripts/benchmark.ipynb,{ws}/model_sources.csv,{ws}/analysis/analysis.tar.gz
environment = "BENCH_MIN_SAMPLES={min_samples} BENCH_EXCLUDED_DOMAINS={excluded}"

container_image = {cpu_image}

request_cpus = 1
request_memory = {cpu_memory}
request_disk = {cpu_disk}

should_transfer_files = YES
when_to_transfer_output = ON_EXIT
transfer_output_files = report.tar.gz

log = job_$(Cluster).log
output = job_$(Cluster).out
error = job_$(Cluster).err

queue
"""


def fail(message: str) -> None:
    raise SystemExit(f"dag_prep: {message}")


def resolve(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def read_config(path: Path, input_dir: Path) -> list:
    """Validate the config before anything is written."""
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        missing = {"model", "label"} - set(reader.fieldnames or [])
        if missing:
            fail(f"{path}: missing column(s) {sorted(missing)}")
        rows = list(reader)
    if not rows:
        fail(f"{path}: no models")

    models, seen = [], set()
    for n, row in enumerate(rows, 2):
        model = (row.get("model") or "").strip()
        label = (row.get("label") or "").strip() or model
        selected = (row.get("selected_csv") or "").strip()
        reuse = (row.get("reuse_run") or "").strip()
        where = f"{path}:{n}"
        if not SAFE_ID.fullmatch(model):
            fail(f"{where}: model {model!r} must use letters, numbers, _ . -")
        if model in seen:
            fail(f"{where}: model {model!r} listed twice")
        seen.add(model)
        if reuse:
            run_dir = resolve(reuse, input_dir)
            archives = sorted((run_dir / "outputs").glob("batch_*.tar.gz"))
            if not archives:
                fail(f"{where}: reuse_run {run_dir} has no outputs/batch_*.tar.gz")
            models.append({"model": model, "label": label, "kind": "reuse",
                           "selected_csv": selected, "run_dir": run_dir,
                           "archives": archives})
        elif selected:
            csv_path = resolve(selected, input_dir)
            if not csv_path.is_file():
                fail(f"{where}: selected_csv {csv_path} does not exist")
            models.append({"model": model, "label": label, "kind": "sample",
                           "selected_csv": selected, "input": csv_path})
        else:
            fail(f"{where}: give selected_csv (to sample) or reuse_run (to reuse)")

    if sum(m["model"] == "native" for m in models) != 1:
        fail("exactly one row must have model 'native': analyze.py compares every "
             "design with the native ensemble of the same domain")
    if len(models) < 2:
        fail("need native plus at least one design model")
    return models


def prepare_run(m: dict, run_folder: str, runs_root: Path, args) -> list:
    """Call prepare.py for one sampled model; return its chunk IDs."""
    cmd = [sys.executable, str(HERE / "prepare.py"),
           "--input", str(m["input"]), "--model", m["model"], "--name", run_folder,
           "--out-root", str(runs_root), "--queue-mode", "node",
           "--chunk-size", str(args.chunk_size), "--samples", str(args.samples),
           "--container-image", args.gpu_image]
    if not args.all_domains:
        cmd += ["--top50", "--domains-file", str(args.domains_file)]
    if args.max_domains:
        cmd += ["--max-domains", str(args.max_domains)]
    if args.max_sequences:
        cmd += ["--max-sequences", str(args.max_sequences)]
    cmd += args.prepare_arg
    print(f"\n--- prepare.py: {m['model']} ---", flush=True)
    result = subprocess.run(cmd, capture_output=True, text=True)
    sys.stderr.write(result.stderr)
    # Its "Submit with: condor_submit ..." hint does not apply inside a DAG.
    sys.stdout.write("".join(line for line in result.stdout.splitlines(keepends=True)
                             if not line.startswith("Submit with:")))
    if result.returncode:
        fail(f"prepare.py failed for {m['model']} (exit {result.returncode})")
    names = (runs_root / run_folder / "chunks.txt").read_text().split()
    ids = []
    for name in names:
        match = re.fullmatch(r"chunk_(\d+)\.csv", name)
        if not match:
            fail(f"unexpected chunk name {name!r} in {run_folder}/chunks.txt")
        ids.append(match.group(1))
    return ids


def node(name: str) -> str:
    """DAG node names: keep them to letters, digits and underscores."""
    return re.sub(r"[^A-Za-z0-9_]", "_", name)


def render_dag(ws: Path, plan: list, shards: list, args) -> str:
    """The DAG text. Pure function of the plan, so it can be tested alone."""
    s = ws / "scripts"
    out = [f"# Generated by dag_prep.py. Submit with: condor_submit_dag {ws}/bioemu.dag",
           f"CONFIG {ws}/bioemu.dag.config", ""]
    for m in plan:
        model, run = m["model"], m["run_folder"]
        collect = node(f"C_{model}")
        out.append(f"# ===== {model} ({m['kind']}, run folder {run}) =====")
        samplers = []
        for cid in m.get("chunk_ids", []):
            name = node(f"S_{model}_{cid}")
            samplers.append(name)
            out += [
                f"JOB {name} sample.sub DIR {ws}/runs/{run}",
                f'VARS {name} chunk_id="{cid}"',
                f"SCRIPT POST {name} {s}/chunk_post.sh {ws}/ledger/{run}.csv {cid} "
                f"$RETURN $RETRY $MAX_RETRIES",
                f"RETRY {name} {args.retries}",
            ]
        out += [
            f"JOB {collect} {ws}/noop.sub NOOP",
            f"SCRIPT POST {collect} {s}/collect.sh {ws} {run} {m['kind']} {args.min_yield}",
        ]
        if samplers:
            out.append(f"PARENT {' '.join(samplers)} CHILD {collect}")
        for sh in (x for x in shards if x["run_folder"] == run):
            name = node(f"A_{sh['name']}")
            out += [
                f"JOB {name} {ws}/analyze_shard.sub",
                f'VARS {name} shard="{sh["name"]}"',
                f"SCRIPT POST {name} {s}/unpack.sh $RETURN "
                f"{ws}/shards/{sh['name']}/shard_{sh['name']}.tar.gz {ws}/shards/{sh['name']}",
                f"RETRY {name} 1",
                f"PARENT {collect} CHILD {name}",
            ]
        out.append("")
    analyses = " ".join(node(f"A_{sh['name']}") for sh in shards)
    out += [
        "# ===== all models =====",
        f"JOB MERGE {ws}/merge.sub",
        f"SCRIPT POST MERGE {s}/unpack.sh $RETURN {ws}/analysis/analysis.tar.gz {ws}",
        "RETRY MERGE 1",
        f"PARENT {analyses} CHILD MERGE",
    ]
    if not args.no_report:
        out += [
            f"JOB REPORT {ws}/report.sub",
            f"SCRIPT POST REPORT {s}/unpack.sh $RETURN {ws}/report/report.tar.gz {ws}/report",
            "RETRY REPORT 1",
            "PARENT MERGE CHILD REPORT",
        ]
    out.append("")
    names = [line.split()[1] for line in out if line.startswith("JOB ")]
    if len(names) != len(set(names)):
        fail("two DAG nodes would get the same name; rename a model "
             "(node names replace every character but letters, digits and _)")
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, type=Path, help="Model config CSV")
    p.add_argument("--name", required=True, help="Workspace name: dags/<name>")
    p.add_argument("--dag-root", type=Path, default=HERE / "dags")
    p.add_argument("--input-dir", type=Path,
                   help="Base for relative paths in the config (default: its directory)")

    g = p.add_argument_group("sampling (passed to prepare.py)")
    g.add_argument("--samples", type=int, default=500)
    g.add_argument("--chunk-size", type=int, default=1)
    g.add_argument("--gpu-image", default=DEFAULT_GPU_IMAGE)
    g.add_argument("--domains-file", type=Path, default=HERE / "top50_domains.txt")
    g.add_argument("--all-domains", action="store_true",
                   help="Sample every domain in the input instead of the cohort")
    g.add_argument("--max-domains", type=int, default=0)
    g.add_argument("--max-sequences", type=int, default=0)
    g.add_argument("--prepare-arg", action="append", default=[],
                   help="Extra prepare.py argument, repeatable, e.g. "
                        "--prepare-arg=--memory --prepare-arg=30GB")

    g = p.add_argument_group("DAG behaviour")
    g.add_argument("--retries", type=int, default=2,
                   help="Retries per sampling chunk before its failure is tolerated")
    g.add_argument("--min-yield", type=float, default=0.95,
                   help="Fraction of a model's chunks that must succeed")
    g.add_argument("--shard-size", type=int, default=100,
                   help="Archives per analysis job")
    g.add_argument("--max-idle", type=int, default=300,
                   help="Most idle jobs DAGMan keeps in the queue")

    g = p.add_argument_group("analysis and report")
    g.add_argument("--cpu-image", default=DEFAULT_CPU_IMAGE,
                   help="Container for the CPU jobs. Requirements are pip-installed "
                        "into the sandbox unless the image already has them.")
    g.add_argument("--cpu-memory", default="8GB")
    g.add_argument("--cpu-disk", default="20GB")
    g.add_argument("--cutoff", type=float, default=0.8)
    g.add_argument("--sequence-separation", type=int, default=4)
    g.add_argument("--pair-rmsd-n", type=int, default=500)
    g.add_argument("--min-samples", type=int, default=100,
                   help="Notebook MIN_SAMPLES")
    g.add_argument("--excluded-domains", default=None,
                   help="Notebook EXCLUDED_DOMAINS, comma-separated ('' for none). "
                        "Default: the notebook's own list.")
    g.add_argument("--no-report", action="store_true")
    args = p.parse_args()

    if not SAFE_ID.fullmatch(args.name):
        p.error("--name must use letters, numbers, underscores, dots or hyphens")
    if not 0 < args.min_yield <= 1:
        p.error("--min-yield must be in (0, 1]")
    if args.retries < 0 or args.shard_size < 1 or args.samples < 1:
        p.error("--retries, --shard-size and --samples must be positive")
    if args.excluded_domains is not None and not re.fullmatch(r"[A-Za-z0-9_,]*",
                                                              args.excluded_domains):
        p.error("--excluded-domains: comma-separated domain IDs only")

    config = args.config.resolve()
    input_dir = (args.input_dir or config.parent).resolve()
    models = read_config(config, input_dir)

    ws = (args.dag_root / args.name).resolve()
    if ws.exists():
        p.error(f"{ws} already exists. To resume it: ./bioemu_dag.sh submit {args.name}")
    # Build beside the target, then rename, so a failure leaves nothing half-made.
    tmp = ws.with_name(f".{args.name}.building")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        build(tmp, ws, models, config, args)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    tmp.rename(ws)

    n_gpu = sum(len(m.get("chunk_ids", [])) for m in models)
    print(f"\nWorkspace:  {ws}")
    for m in models:
        what = (f"{len(m['chunk_ids'])} GPU jobs" if m["kind"] == "sample"
                else f"reusing {len(m['archives'])} archives")
        print(f"  {m['model']:<24} {m['run_folder']:<32} {what}")
    print(f"GPU jobs:   {n_gpu}")
    print(f"Submit:     condor_submit_dag -maxidle {args.max_idle} {ws}/bioemu.dag")


def build(tmp: Path, ws: Path, models: list, config: Path, args) -> None:
    """Write the workspace into tmp, with every path pointing at its final
    location ws."""
    for d in ("runs", "ledger", "collect", "shards", "analysis", "report", "scripts"):
        (tmp / d).mkdir()

    for f in SCRIPTS.iterdir():
        shutil.copy2(f, tmp / "scripts" / f.name)
    for f in ("analyze.py", "benchmark.ipynb"):
        shutil.copy2(HERE / f, tmp / "scripts" / f)
    shutil.copy2(config, tmp / "model_config.csv")

    suffix = f"{'all' if args.all_domains else 'top50'}_{args.samples}"
    used_folders = set()
    for m in models:
        if m["kind"] == "sample":
            m["run_folder"] = f"{m['model']}_{suffix}"
            m["chunk_ids"] = prepare_run(m, m["run_folder"], tmp / "runs", args)
            m["expected"] = [ws / "runs" / m["run_folder"] / "outputs" / f"batch_{c}.tar.gz"
                             for c in m["chunk_ids"]]
            (tmp / "ledger" / f"{m['run_folder']}.csv").touch()
        else:
            m["run_folder"] = m["run_dir"].name
            m["expected"] = m["archives"]
        if m["run_folder"] in used_folders:
            fail(f"two models would share run folder {m['run_folder']!r}")
        used_folders.add(m["run_folder"])

    with (tmp / "model_sources.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_folder", "model", "label", "selected_csv"])
        for m in models:
            w.writerow([m["run_folder"], m["model"], m["label"], m["selected_csv"]])

    shards = []
    for m in models:
        exp = m["expected"]
        for k, start in enumerate(range(0, len(exp), args.shard_size)):
            name = f"{m['run_folder']}__s{k:03d}"
            (tmp / "shards" / name).mkdir()
            (tmp / "shards" / name / "expected.txt").write_text(
                "".join(f"{a}\n" for a in exp[start:start + args.shard_size]))
            shards.append({"name": name, "run_folder": m["run_folder"]})

    fmt = dict(
        ws=ws, cpu_image=args.cpu_image, cpu_memory=args.cpu_memory,
        cpu_disk=args.cpu_disk,
        analysis_args=ANALYSIS_ARGS.format(cutoff=args.cutoff,
                                           sep=args.sequence_separation,
                                           pair_rmsd_n=args.pair_rmsd_n),
        min_samples=args.min_samples,
        excluded="" if args.excluded_domains is None else args.excluded_domains,
    )
    (tmp / "noop.sub").write_text(NOOP_SUB)
    (tmp / "analyze_shard.sub").write_text(SHARD_SUB.format(**fmt))
    shard_inputs = ",".join(f"{ws}/shards/{sh['name']}/shard_{sh['name']}.tar.gz"
                            for sh in shards)
    (tmp / "merge.sub").write_text(MERGE_SUB.format(
        shard_inputs=shard_inputs, **fmt))
    report = REPORT_SUB.format(**fmt)
    if args.excluded_domains is None:
        report = report.replace(" BENCH_EXCLUDED_DOMAINS=", "")
    (tmp / "report.sub").write_text(report)

    (tmp / "bioemu.dag").write_text(render_dag(ws, models, shards, args))
    (tmp / "bioemu.dag.config").write_text(
        "# DAGMan settings for this workspace\n"
        f"DAGMAN_MAX_JOBS_IDLE = {args.max_idle}\n"
        "DAGMAN_MAX_POST_SCRIPTS = 20\n")
    (tmp / "dag_prep.json").write_text(json.dumps({
        "argv": sys.argv, "config": str(config),
        "models": [{k: str(v) for k, v in m.items()
                    if k in ("model", "label", "kind", "run_folder", "selected_csv")}
                   for m in models],
        "n_gpu_jobs": sum(len(m.get("chunk_ids", [])) for m in models),
        "n_shards": len(shards),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
