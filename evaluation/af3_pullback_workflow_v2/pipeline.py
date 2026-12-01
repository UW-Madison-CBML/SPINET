#!/usr/bin/env python3
"""Driver for the AF3 template-pullback workflow.

Every path in this workflow is a function of three things: the temperature, the
method, and whether the structures are targets or decoys. Running a method by
hand means retyping its name in about fifteen places, and a single typo produces
a batch that looks fine and scores the wrong thing. This driver derives all the
paths instead.

    python pipeline.py plan   --method adflip --kind decoy   # commands, run nothing
    python pipeline.py run    --method adflip --kind decoy --through queue
    python pipeline.py verify --method adflip --kind decoy
    python pipeline.py status

Stages, in order:

    select     raw prediction CSV            -> selected/<method>_<T>_selected.csv
    build      selected + shared assets      -> af3_batch_<T>_<tag>/{packages,references,manifests}
    queue      packages manifest             -> manifests/queue_<T>_<tag>.tsv  (headerless)
    push       packages + queue              -> CHTC run directory
    (submit)   condor_submit on CHTC         -> results/*.tar.gz
    pull       CHTC results                  -> af3_batch_<T>_<tag>/results
    unpack     results/*.tar.gz              -> af3_batch_<T>_<tag>/af3_output
    score      af3_output + references       -> scores/<scores_dir>
    normalize  decoy scores + target states  -> sequence_state_decoy_normalized.csv

`push`, `submit` and `pull` touch CHTC, so `run` prints them and does not
execute them. Everything else runs locally.
"""
from __future__ import annotations

import argparse
import csv
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable

LOCAL_STAGES = ["select", "build", "queue", "unpack", "score", "normalize"]
DEFAULT_THROUGH = "queue"   # everything that can run before the cluster
REMOTE_STAGES = ["push", "submit", "pull"]
ALL_STAGES = ["select", "build", "queue", "push", "submit", "pull",
              "unpack", "score", "normalize"]

TARGET_SCORE_FILES = ("all_af3_samples.csv", "sequence_state_summary.csv",
                      "sequence_summary.csv", "domain_summary.csv")
DECOY_SCORE_FILES = ("all_af3_samples.csv", "sequence_decoy_summary.csv")


# --------------------------------------------------------------------------- #
# registry and paths
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Method:
    method: str
    temperature: str
    raw_csv: str
    n_per_domain: int
    kinds: tuple
    scores_dir: str
    decoy_scores_dir: str
    label: str
    builder: str          # fast | native_pca | native_dir
    states_source: str    # conformation source, native builders only


def load_methods(path: Path = HERE / "methods.csv") -> dict:
    out = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            m = Method(
                method=row["method"].strip(),
                temperature=row["temperature"].strip(),
                raw_csv=(row.get("raw_csv") or "").strip(),
                n_per_domain=int(row.get("n_per_domain") or 5),
                kinds=tuple((row.get("kinds") or "target").split("+")),
                scores_dir=(row.get("scores_dir") or "").strip(),
                decoy_scores_dir=(row.get("decoy_scores_dir") or "").strip(),
                label=(row.get("label") or row["method"]).strip(),
                builder=(row.get("builder") or "fast").strip(),
                states_source=(row.get("states_source") or "").strip(),
            )
            key = (m.method, m.temperature)
            if key in out:
                raise SystemExit(f"{path}: duplicate entry {key}")
            out[key] = m
    seen = {}
    for key, m in out.items():
        for column, value in (("scores_dir", m.scores_dir),
                              ("decoy_scores_dir", m.decoy_scores_dir)):
            if not value:
                continue
            if value in seen:
                raise SystemExit(
                    f"{path}: {column} {value!r} is claimed by both {seen[value]} "
                    f"and {key}. One scores directory belongs to one run.")
            seen[value] = key
    return out


@dataclass(frozen=True)
class Run:
    """Every path the workflow touches, derived from method/temperature/kind."""
    spec: Method
    kind: str
    root: Path

    @property
    def method(self) -> str:
        return self.spec.method

    @property
    def temperature(self) -> str:
        return self.spec.temperature

    @property
    def tag(self) -> str:
        """Name used in package IDs, batch directory and manifest filenames."""
        return self.method if self.kind == "target" else f"{self.method}_decoy"

    @property
    def stem(self) -> str:
        return f"{self.temperature}_{self.tag}"

    # inputs
    @property
    def raw(self) -> Path:
        return self.root / "raw_sequences_csv" / self.spec.raw_csv

    @property
    def split_csv(self) -> Path:
        return self.root / "split" / f"mdcath_{self.temperature}_0_topology_split.csv"

    @property
    def assets(self) -> Path:
        return self.root / f"shared_{self.temperature}"

    # selection: shared between the target and decoy run of one method
    @property
    def selected(self) -> Path:
        return self.root / "selected" / f"{self.method}_{self.temperature}_selected.csv"

    # batch
    @property
    def batch(self) -> Path:
        return self.root / f"af3_batch_{self.temperature}_{self.tag}"

    @property
    def packages(self) -> Path:
        return self.batch / "packages"

    @property
    def references(self) -> Path:
        return self.batch / "references"

    @property
    def results(self) -> Path:
        return self.batch / "results"

    @property
    def af3_output(self) -> Path:
        return self.batch / "af3_output"

    @property
    def packages_manifest(self) -> Path:
        return self.batch / "manifests" / f"packages_{self.stem}.tsv"

    @property
    def jobs_manifest(self) -> Path:
        return self.batch / "manifests" / f"af3_jobs_{self.stem}.tsv"

    @property
    def queue_file(self) -> Path:
        return self.batch / "manifests" / f"queue_{self.stem}.tsv"

    @property
    def failures(self) -> Path:
        return self.batch / "manifests" / f"build_failures_{self.stem}.csv"

    # scores
    @property
    def scores(self) -> Path:
        name = (self.spec.decoy_scores_dir if self.kind == "decoy"
                else self.spec.scores_dir) or f"{self.tag}_scores"
        return self.root / "scores" / name

    @property
    def target_scores(self) -> Path:
        name = self.spec.scores_dir or f"{self.method}_scores"
        return self.root / "scores" / name

    @property
    def remote(self) -> str:
        return f"~/AF/production_run_{self.temperature}_{self.tag}"


def make_run(methods, method, temperature, kind, root) -> Run:
    spec = methods.get((method, temperature))
    if spec is None:
        raise SystemExit(
            f"{method!r} at {temperature}K is not in methods.csv. Known: "
            + ", ".join(f"{m}@{t}" for m, t in sorted(methods)))
    if kind not in spec.kinds:
        raise SystemExit(
            f"methods.csv lists kinds={'+'.join(spec.kinds)} for {method}@{temperature}; "
            f"add {kind!r} there before running it.")
    return Run(spec=spec, kind=kind, root=root)


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #

def commands(run: Run, host: str, workers: int = 1) -> list:
    """(stage, argv or shell string, is_remote, skip_reason) in workflow order."""
    out = []
    native = run.spec.builder.startswith("native") and run.kind == "target"

    if native:
        out.append(("select", None, False,
                    "native sequences are read out of the conformations themselves"))
    elif run.kind == "decoy":
        out.append(("select", None, False, "a decoy run reuses the target selection"))
    elif run.kind == "target" and run.spec.raw_csv:
        argv = [PY, str(HERE / "select_sequences.py"),
                "--csv", str(run.raw), "--method", run.method,
                "--temperature", run.temperature,
                "--n-per-domain", str(run.spec.n_per_domain),
                "--out", str(run.selected)]
        if run.split_csv.exists():
            argv += ["--split-csv", str(run.split_csv)]
        out.append(("select", argv, False, None))
    else:
        out.append(("select", None, False,
                    f"methods.csv gives no raw_csv for {run.method}"))

    if native:
        flag = "--pca-tar-dir" if run.spec.builder == "native_pca" else "--states-dir"
        source = run.spec.states_source or "../full_pca"
        if not Path(source).is_absolute():
            source = str((run.root / source).resolve())
        out.append(("build", [PY, str(HERE / "build_native_pullback_batch.py"),
                              flag, source,
                              "--temperature", run.temperature,
                              "--export-selected", str(run.selected),
                              "--out", str(run.batch)], False, None))
    else:
        out.append(("build", [PY, str(HERE / "build_pullback_batch_fast.py"),
                              "--assets-dir", str(run.assets),
                              "--sequences", str(run.selected),
                              "--temperature", run.temperature,
                              "--method", run.method,
                              "--structure-kind", run.kind,
                              "--workers", "4",
                              "--out", str(run.batch)], False, None))

    out.append(("queue", [PY, str(HERE / "make_condor_queue.py"),
                          "--packages-manifest", str(run.packages_manifest),
                          "--out", str(run.queue_file)], False, None))

    out.append(("push", f"ssh {host} 'mkdir -p {run.remote}/manifests {run.remote}/packages "
                        f"{run.remote}/logs {run.remote}/results'\n"
                        f"rsync -av {shlex.quote(str(run.queue_file))} "
                        f"{host}:{run.remote}/manifests/\n"
                        f"rsync -av {shlex.quote(str(run.packages) + '/')} "
                        f"{host}:{run.remote}/packages/", True, None))

    out.append(("submit", f"ssh {host}  # then, on CHTC:\n"
                          f"  cd {run.remote} && cp ../template/af3.bin.zst "
                          f"../template/af3_domain_batch_v2.sub "
                          f"../template/run_af3_domain_batch.sh . \\\n"
                          f"    && chmod +x run_af3_domain_batch.sh \\\n"
                          f"    && condor_submit af3_domain_batch_v2.sub "
                          f"queue_file=manifests/{run.queue_file.name}", True, None))

    # The remote side is quoted as one string so the remote shell, not the local
    # one, expands both ~ and the glob.
    out.append(("pull", f'rsync -av "{host}:{run.remote}/results/*.tar.gz" '
                        f'"{run.results}/"', True, None))

    out.append(("unpack", [PY, str(HERE / "unpack_af3_results.py"),
                           "--results-dir", str(run.results),
                           "--out", str(run.af3_output),
                           "--skip-existing"], False, None))

    scorer = HERE / ("score_decoy_pullback_batch.py" if run.kind == "decoy"
                     else "score_pullback_batch.py")
    out.append(("score", [PY, str(scorer),
                          "--manifest", str(run.jobs_manifest),
                          "--references-dir", str(run.references),
                          "--af3-output-dir", str(run.af3_output),
                          "--workers", str(workers),
                          "--out", str(run.scores)], False, None))

    if run.kind == "decoy":
        out.append(("normalize", [PY, str(HERE / "normalize_target_by_decoy.py"),
                                  "--target-sequence-state",
                                  str(run.target_scores / "sequence_state_summary.csv"),
                                  "--decoy-sequence-summary",
                                  str(run.scores / "sequence_decoy_summary.csv"),
                                  "--out",
                                  str(run.scores / "sequence_state_decoy_normalized.csv")], False, None))
    else:
        out.append(("normalize", None, False, "target runs are not normalized"))
    return out


def render(cmd) -> str:
    return cmd if isinstance(cmd, str) else " ".join(shlex.quote(c) for c in cmd)


def dynamicmpnn_src() -> Path | None:
    """Where `dynamicmpnn` lives. The scoring and packaging scripts import it to
    write AF3 JSONs and template CIFs, and it is usually a sibling checkout
    rather than an installed package.

    The guess is anchored on this file, not on --root: the checkout sits beside
    the repository, wherever the data happens to live."""
    import os
    env = os.environ.get("DYNAMICMPNN_SRC")
    if env:
        return Path(env)
    guess = HERE.parents[2] / "DynamicMPNN" / "src"
    return guess if (guess / "dynamicmpnn").is_dir() else None


def subprocess_env() -> dict:
    import os
    env = dict(os.environ)
    src = dynamicmpnn_src()
    if src:
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src}{os.pathsep}{existing}" if existing else str(src)
    return env


def cmd_plan(args, methods):
    run = make_run(methods, args.method, args.temperature, args.kind, args.root)
    print(f"# {run.spec.label}  method={run.method}  T={run.temperature}  kind={run.kind}")
    print(f"# batch   {run.batch}")
    print(f"# scores  {run.scores}")
    print(f"# remote  {run.remote}\n")
    for stage, cmd, remote, reason in commands(run, args.host, args.workers):
        if cmd is None:
            print(f"## {stage}  (skipped: {reason})\n")
            continue
        print(f"## {stage}" + ("  [CHTC]" if remote else ""))
        print(render(cmd) + "\n")


def cmd_run(args, methods):
    run = make_run(methods, args.method, args.temperature, args.kind, args.root)
    # Default stops at queue: unpack and score need results that only exist
    # after the cluster round trip, so running them here would always fail.
    through = args.through or DEFAULT_THROUGH
    todo = LOCAL_STAGES[:LOCAL_STAGES.index(through) + 1]
    if args.stage:
        todo = [args.stage]
    for stage, cmd, remote, reason in commands(run, args.host, args.workers):
        if stage not in todo:
            continue
        if remote:
            print(f"## {stage} is a CHTC step; run it yourself:\n{render(cmd)}\n")
            continue
        if cmd is None:
            print(f"## {stage}: skipped, {reason}")
            continue
        print(f"\n=== {stage} ===\n{render(cmd)}", flush=True)
        if args.dry_run:
            continue
        if stage == "build" and dynamicmpnn_src() is None:
            raise SystemExit(
                "build needs the `dynamicmpnn` package, which is imported by "
                "build_pullback_batch_fast.py to write the AF3 JSONs and template "
                "CIFs.\nSet DYNAMICMPNN_SRC to the DynamicMPNN checkout's src/ "
                "directory, or install the package.")
        r = subprocess.run(cmd, cwd=run.root, env=subprocess_env())
        if r.returncode != 0:
            raise SystemExit(f"{stage} failed with exit code {r.returncode}")


# --------------------------------------------------------------------------- #
# verification
# --------------------------------------------------------------------------- #

def count_rows(path: Path, header: bool = True) -> int:
    with path.open() as f:
        n = sum(1 for _ in f)
    return n - 1 if header and n else n


def read_tsv(path: Path) -> list:
    with path.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


class Report:
    def __init__(self, title):
        self.title = title
        self.rows = []

    def add(self, stage, ok, message):
        self.rows.append((stage, ok, message))

    def ok(self, stage, message):
        self.add(stage, True, message)

    def fail(self, stage, message):
        self.add(stage, False, message)

    def skip(self, stage, message):
        self.add(stage, None, message)

    def show(self) -> int:
        print(f"\n=== {self.title} ===")
        bad = 0
        for stage, ok, message in self.rows:
            mark = "ok  " if ok else ("FAIL" if ok is False else "--  ")
            if ok is False:
                bad += 1
            print(f"  [{mark}] {stage:10s} {message}")
        return bad


def verify(run: Run) -> Report:
    rep = Report(f"{run.spec.label}  {run.method}@{run.temperature}  kind={run.kind}")

    # --- select -----------------------------------------------------------
    if run.spec.builder.startswith("native") and run.kind == "target":
        source = Path(run.spec.states_source or "")
        if not source.is_absolute():
            source = run.root / source
        if source.exists():
            rep.skip("select", f"native sequences come from the conformations in {source}")
        else:
            rep.fail("select", f"conformation source {source} is missing; "
                               f"set states_source in methods.csv")
    else:
        # Only a design run has a selected-sequence CSV to check.
        if not run.selected.exists():
            rep.fail("select", f"missing {run.selected}")
            return rep
        if run.spec.raw_csv and not run.raw.exists():
            rep.skip("select", f"raw predictions {run.raw} are not on this machine; "
                               f"the selection cannot be regenerated here")
        sel = list(csv.DictReader(run.selected.open(newline="")))
        need = {"domain", "method", "sequence", "design_id"}
        missing = need - set(sel[0] if sel else {})
        # Columns the current select_sequences.py writes; older files predate them.
        modern = {"window_id", "start_idx", "end_idx", "sequence_length",
                  "duplicate_count", "source_row", "selection_basis", "source_csv"}
        if sel and (absent := modern - set(sel[0])):
            rep.skip("select", f"{run.selected.name} uses the legacy schema "
                               f"(no {', '.join(sorted(absent)[:3])}, ...); re-running select "
                               f"reproduces the same sequences with more columns")
        if missing:
            rep.fail("select", f"{run.selected.name}: missing columns {sorted(missing)}")
        else:
            bad_method = {r["method"] for r in sel} - {run.method}
            domains = {r["domain"] for r in sel}
            msg = f"{len(sel)} sequences over {len(domains)} domains"
            if bad_method:
                rep.fail("select", f"{msg}; unexpected method labels {sorted(bad_method)}")
            else:
                rep.ok("select", msg)

    # --- build ------------------------------------------------------------
    if not run.packages_manifest.exists():
        rep.skip("build", f"not built yet ({run.packages_manifest} absent)")
        return rep
    pkgs = read_tsv(run.packages_manifest)
    n_tar = len(list(run.packages.glob("*.tar.gz"))) if run.packages.is_dir() else 0
    if n_tar != len(pkgs):
        rep.fail("build", f"{n_tar} package tarballs but {len(pkgs)} manifest rows")
    else:
        rep.ok("build", f"{len(pkgs)} packages == manifest rows")

    jobs = read_tsv(run.jobs_manifest) if run.jobs_manifest.exists() else []
    expected_jobs = sum(int(p["n_af3_jobs"]) for p in pkgs) if pkgs else 0
    if not jobs:
        rep.fail("build", f"missing {run.jobs_manifest.name}")
    elif len(jobs) != expected_jobs:
        rep.fail("build", f"{len(jobs)} job rows but packages claim {expected_jobs}")
    else:
        rep.ok("build", f"{len(jobs)} AF3 jobs == sum of n_af3_jobs")

    # Manifests written by older builder versions lack some of these columns;
    # report that rather than crashing, since those batches still exist.
    for column, expected in (("structure_kind", run.kind), ("method", run.method)):
        present = {j[column] for j in jobs if column in j}
        if not present:
            rep.skip("build", f"job manifest has no {column!r} column (built by an older version)")
        elif present - {expected}:
            rep.fail("build", f"job rows carry {column} {sorted(present)}, expected {expected!r}")
    bad_prefix = [p["package_id"] for p in pkgs
                  if not p["package_id"].startswith(f"{run.temperature}__{run.tag}__")]
    if bad_prefix:
        rep.fail("build", f"{len(bad_prefix)} package IDs do not start with "
                          f"{run.temperature}__{run.tag}__ (e.g. {bad_prefix[0]})")

    if run.failures.exists():
        n_fail = count_rows(run.failures)
        (rep.ok if n_fail == 0 else rep.fail)("build", f"{n_fail} build failures")

    if run.references.is_dir():
        ref_dirs = {p.name for p in run.references.iterdir() if p.is_dir()}
        job_domains = {j["domain"] for j in jobs}
        if ref_dirs != job_domains:
            rep.fail("build", f"references/ has {len(ref_dirs)} domains, jobs have "
                              f"{len(job_domains)}; missing {sorted(job_domains - ref_dirs)[:3]}")
        else:
            rep.ok("build", f"references/ covers all {len(ref_dirs)} domains")
        absent = [j["reference_pdb"] for j in jobs[:2000]
                  if "reference_pdb" in j and not (run.batch / j["reference_pdb"]).exists()][:3]
        if absent:
            rep.fail("build", f"reference_pdb paths do not resolve, e.g. {absent[0]}")

    # --- queue ------------------------------------------------------------
    if not run.queue_file.exists():
        rep.skip("queue", "not generated yet")
    else:
        qrows = [l.rstrip("\n").split("\t") for l in run.queue_file.read_text().splitlines() if l.strip()]
        first = qrows[0][0] if qrows else ""
        if first == "package_id":
            rep.fail("queue", "queue file still has a header row; HTCondor would submit it as a job")
        elif len(qrows) != len(pkgs):
            rep.fail("queue", f"{len(qrows)} queue rows but {len(pkgs)} packages")
        else:
            missing_tar = [r[1] for r in qrows if not (run.batch / r[1]).exists()][:3]
            if missing_tar:
                rep.fail("queue", f"queue points at missing tarballs, e.g. {missing_tar[0]}")
            else:
                rep.ok("queue", f"{len(qrows)} rows, headerless, every package_tar present")

    # --- transfer ---------------------------------------------------------
    if not run.results.is_dir() or not any(run.results.glob("*.tar.gz")):
        rep.skip("pull", "no results downloaded yet")
        return rep
    got = {p.name[len("af3_results_"):-len(".tar.gz")]
           for p in run.results.glob("af3_results_*.tar.gz")}
    want = {p["package_id"] for p in pkgs}
    if got != want:
        rep.fail("pull", f"{len(got)}/{len(want)} results; missing "
                         f"{sorted(want - got)[:3]}{' ...' if len(want - got) > 3 else ''}")
    else:
        rep.ok("pull", f"all {len(got)} package results downloaded")

    # --- unpack -----------------------------------------------------------
    if not run.af3_output.is_dir():
        rep.skip("unpack", "not unpacked yet")
        return rep
    # dot-directories are bookkeeping markers written by unpack_af3_results.py
    have = {p.name for p in run.af3_output.iterdir()
            if p.is_dir() and not p.name.startswith(".")}
    want_jobs = {j["job_name"] for j in jobs}
    lower = {h.lower() for h in have}
    missing = sorted(j for j in want_jobs if j.lower() not in lower)
    extra = sorted(h for h in have if h.lower() not in {w.lower() for w in want_jobs})
    if missing or extra:
        rep.fail("unpack", f"{len(have)} folds vs {len(want_jobs)} jobs; "
                           f"missing {len(missing)} {missing[:2]}, extra {len(extra)} {extra[:2]}")
    else:
        rep.ok("unpack", f"all {len(want_jobs)} AF3 folds present")

    # --- score ------------------------------------------------------------
    wanted_files = DECOY_SCORE_FILES if run.kind == "decoy" else TARGET_SCORE_FILES
    local_scores = run.batch / "scores"
    if not run.scores.is_dir():
        if local_scores.is_dir():
            rep.fail("score", f"scores are in {local_scores} but not in the canonical "
                              f"{run.scores}; downstream analysis reads the canonical path")
        else:
            rep.skip("score", "not scored yet")
        return rep
    absent = [f for f in wanted_files if not (run.scores / f).exists()]
    if absent:
        rep.fail("score", f"{run.scores.name} missing {absent}")
        return rep
    key = "sequence_decoy_summary.csv" if run.kind == "decoy" else "sequence_state_summary.csv"
    n_rows = count_rows(run.scores / key)
    if jobs and n_rows != len(jobs):
        rep.fail("score", f"{key}: {n_rows} rows but {len(jobs)} AF3 jobs")
    else:
        rep.ok("score", f"{run.scores.name}: {n_rows} rows == AF3 jobs")

    # --- normalize --------------------------------------------------------
    if run.kind != "decoy":
        rep.skip("normalize", "target runs are not normalized")
    else:
        norm = run.scores / "sequence_state_decoy_normalized.csv"
        tgt = run.target_scores / "sequence_state_summary.csv"
        if not norm.exists():
            rep.fail("normalize", f"missing {norm.name}"
                     + ("" if tgt.exists() else f"; target scores {tgt} are also absent"))
        elif not tgt.exists():
            rep.fail("normalize", f"{norm.name} exists but its target input {tgt} does not")
        else:
            rep.ok("normalize", f"{norm.name}: {count_rows(norm)} rows "
                                f"(target input {count_rows(tgt)} rows)")
    return rep


def cmd_verify(args, methods):
    runs = []
    if args.method:
        runs.append(make_run(methods, args.method, args.temperature, args.kind, args.root))
    else:
        for (_, _), spec in sorted(methods.items()):
            for kind in spec.kinds:
                runs.append(Run(spec=spec, kind=kind, root=args.root))
    bad = 0
    for run in runs:
        bad += verify(run).show()
    print(f"\n{len(runs)} run(s) checked, {bad} problem(s).")
    return 1 if bad else 0


def cmd_status(args, methods):
    print(f"{'method':22s} {'T':>4s} {'kind':7s} "
          f"{'sel':>6s} {'pkgs':>6s} {'queue':>6s} {'res':>6s} {'folds':>7s} {'scores':>7s}")
    for (_, _), spec in sorted(methods.items()):
        for kind in spec.kinds:
            r = Run(spec=spec, kind=kind, root=args.root)
            sel = len(list(csv.DictReader(r.selected.open(newline="")))) if r.selected.exists() else 0
            pk = count_rows(r.packages_manifest) if r.packages_manifest.exists() else 0
            q = len([l for l in r.queue_file.read_text().splitlines() if l.strip()]) \
                if r.queue_file.exists() else 0
            res = len(list(r.results.glob("*.tar.gz"))) if r.results.is_dir() else 0
            folds = len([p for p in r.af3_output.iterdir()
                         if p.is_dir() and not p.name.startswith(".")]) \
                if r.af3_output.is_dir() else 0
            sc = "yes" if r.scores.is_dir() else ("batch" if (r.batch / "scores").is_dir() else "-")
            print(f"{spec.method:22s} {spec.temperature:>4s} {kind:7s} "
                  f"{sel:>6d} {pk:>6d} {q:>6d} {res:>6d} {folds:>7d} {sc:>7s}")
    return 0


# --------------------------------------------------------------------------- #


def cmd_assets(args, methods):
    """Print the one-off chain that builds shared_<T>/ for a new temperature."""
    T = args.temperature
    root, shared = args.root, args.root / f"shared_{T}"
    pca = args.pca_dir or (root.parent / ("full_pca" if T == "320" else f"full_pca_{T}"))
    steps = [
        ("native batch straight from the conformation tarballs; the native "
         "sequence is read out of the states themselves",
         [PY, str(HERE / "build_native_pullback_batch.py"), "--pca-tar-dir", str(pca),
          "--temperature", T, "--out", str(root / f"af3_batch_{T}_native")]),
        ("lift the target assets out of it",
         [PY, str(HERE / "prepare_shared_pullback_assets.py"),
          "--source-batch", str(root / f"af3_batch_{T}_native"),
          "--temperature", T, "--out", str(shared), "--hardlink-references"]),
        ("choose one structurally unrelated decoy per domain (needs foldseek)",
         [PY, str(HERE / "build_decoy_map_foldseek.py"),
          "--references-root", str(shared / "references"),
          "--work-dir", str(shared / "decoys" / "foldseek_work"),
          "--out", str(shared / "manifests" / f"decoy_map_{T}.csv"),
          "--selected-pdb-dir", str(shared / "decoys" / "selected_pdb"),
          "--threads", "8", "--seed", "42", "--tm-cutoff", "0.4"]),
        ("USalign fallback for domains foldseek could not place",
         [PY, str(HERE / "fill_failed_decoys.py"),
          "--references-root", str(shared / "references"),
          "--decoy-map", str(shared / "manifests" / f"decoy_map_{T}.csv"),
          "--failures", str(shared / "manifests" / f"decoy_map_{T}_failures.txt"),
          "--selected-pdb-dir", str(shared / "decoys" / "selected_pdb")]),
        ("check the map's invariants",
         [PY, str(HERE / "validate_decoy_map_foldseek.py"),
          "--decoy-map", str(shared / "manifests" / f"decoy_map_{T}.csv"),
          "--tm-cutoff", "0.4"]),
        ("build the decoy assets from that map",
         [PY, str(HERE / "prepare_shared_pullback_assets.py"), "--structure-kind", "decoy",
          "--decoy-map", str(shared / "manifests" / f"decoy_map_{T}.csv"),
          "--selected-pdb-dir", str(shared / "decoys" / "selected_pdb"),
          "--temperature", T, "--out", str(shared)]),
    ]
    print(f"# shared assets for {T}K -> {shared}")
    print("# steps 3-6 are only needed for the decoy baseline\n")
    for i, (why, cmd) in enumerate(steps, 1):
        print(f"## {i}. {why}")
        print(render(cmd) + "\n")
    print("# these are one-off and need external binaries, so they are printed, "
          "not run.")
    return 0


def cmd_summarize(args, methods):
    """Cross-method summary tables from whatever has been scored."""
    specs, skipped = [], []
    for (_, _), spec in sorted(methods.items()):
        for kind in spec.kinds:
            r = Run(spec=spec, kind=kind, root=args.root)
            if args.kinds != "both" and kind != args.kinds:
                continue
            if args.methods and spec.method not in args.methods.split(","):
                continue
            multi_temp = sum(1 for (m, _) in methods if m == spec.method) > 1
            stem = f"{spec.method}_{spec.temperature}" if multi_temp else spec.method
            name = stem if kind == "target" else f"{stem}_decoy"
            if r.scores.is_dir():
                specs.append((name, r.scores))
            else:
                skipped.append(name)
    if skipped:
        print(f"not scored yet, skipping: {', '.join(sorted(skipped))}\n")
    if not specs:
        raise SystemExit("nothing scored yet")
    cmd = [PY, str(HERE / "summarize_af3_scores.py")]
    for name, path in specs:
        cmd += ["--model", f"{name}={path}"]
    if args.common_domains:
        cmd.append("--common-domains")
    cmd += ["--out", str(args.out)]
    print(f"=== summarize ({len(specs)} models) ===\n{render(cmd)}", flush=True)
    if args.dry_run:
        return 0
    return subprocess.run(cmd, cwd=args.root, env=subprocess_env()).returncode


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", type=Path, default=HERE,
                        help="workflow directory holding selected/, scores/, af3_batch_*/")
    common.add_argument("--host", default="zyan229@ap2002.chtc.wisc.edu")
    sub = p.add_subparsers(dest="command", required=True)

    def add_selector(sp, method_required=True):
        sp.add_argument("--method", required=method_required)
        sp.add_argument("--temperature", default="320")
        sp.add_argument("--kind", choices=["target", "decoy"], default="target")
        sp.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                        help="Parallel domain shards for the score stage")

    sp = sub.add_parser("plan", parents=[common], help="print every command for one run, execute nothing")
    add_selector(sp)
    sp.set_defaults(func=cmd_plan)

    sp = sub.add_parser("run", parents=[common], help="execute the local stages of one run")
    add_selector(sp)
    sp.add_argument("--stage", choices=LOCAL_STAGES, help="run exactly this stage")
    sp.add_argument("--through", choices=LOCAL_STAGES,
                    help=f"run from the beginning through this stage "
                         f"(default {DEFAULT_THROUGH}; unpack and score need the "
                         f"cluster results, so ask for them explicitly)")
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("verify", parents=[common], help="check the inputs and outputs of each stage")
    add_selector(sp, method_required=False)
    sp.set_defaults(func=cmd_verify)

    sp = sub.add_parser("status", parents=[common], help="one line per run showing how far it got")
    sp.set_defaults(func=cmd_status)

    sp = sub.add_parser("assets", parents=[common], help="print the one-off shared-asset bootstrap")
    sp.add_argument("--temperature", default="320")
    sp.add_argument("--pca-dir", type=Path,
                    help="Directory of conformation tarballs (default ../full_pca[_T])")
    sp.set_defaults(func=cmd_assets)

    sp = sub.add_parser("summarize", parents=[common], help="cross-method summary tables")
    sp.add_argument("--methods", help="comma-separated subset; default every scored run")
    sp.add_argument("--kinds", choices=["target", "decoy", "both"], default="target")
    sp.add_argument("--common-domains", action="store_true")
    sp.add_argument("--out", type=Path, default=Path("summarized"))
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_summarize)

    args = p.parse_args()
    methods = load_methods()
    sys.exit(args.func(args, methods) or 0)


if __name__ == "__main__":
    main()
