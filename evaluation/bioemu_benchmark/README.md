# BioEmu ensemble benchmark

Do designed sequences give BioEmu ensembles with properties like those of the
native sequence?

For every domain this pipeline samples a structural ensemble with
[BioEmu](https://github.com/microsoft/bioemu) v1.1 from the **native** sequence
and from each **designed** sequence, then compares the designed ensemble with
the native ensemble of the same domain. Nothing is selected by AF3 or any other
score: every candidate is sampled, and candidates are averaged within a domain
after quality filtering.

It is model-agnostic. Any inverse-folding method that can emit one CSV of
designed sequences can be added with one command and one row in a config file.

```
selected sequences CSV
   -> prepare.py          build one HTCondor run per model
   -> HTCondor + BioEmu   one GPU job per sequence  ->  batch_*.tar.gz
   -> analyze.py          MDTraj metrics + candidate-vs-native comparison (CPU)
   -> benchmark.ipynb     matched cohort, summary table, plots
```

Sampling needs a Linux GPU and a BioEmu install. Everything after it runs on a
laptop. This directory contains scheduling and analysis code only, no model
weights.

---

## Start here

Run everything from this directory, and give external inputs absolute paths:
`bench.sh` and the scripts resolve relative paths against their own location.

```bash
cd evaluation/bioemu_benchmark
pip install -r requirements-analysis.txt
```

**On the submit node.** One run per design model, plus `native`: it is the
reference every design is compared against, so it is not optional.

```bash
./bench.sh prepare native  /abs/path/native_selected.csv  --container-image osdf:///path/to/your/bioemu.sif
./bench.sh prepare mymodel /abs/path/mymodel_selected.csv --container-image osdf:///path/to/your/bioemu.sif

# subshells, so you stay in this directory
(cd runs/native_top50_500  && condor_submit sample.sub)
(cd runs/mymodel_top50_500 && condor_submit sample.sub)
```

**Back here, once the jobs finish.** Collect every run you submitted, native
included:

```bash
mkdir -p comparisons/native_top50_500 comparisons/mymodel_top50_500
rsync -av "USER@HOST:~/<project>/runs/native_top50_500/outputs/batch_*.tar.gz"  comparisons/native_top50_500/
rsync -av "USER@HOST:~/<project>/runs/mymodel_top50_500/outputs/batch_*.tar.gz" comparisons/mymodel_top50_500/
```

Add one row per run to `model_sources.csv`, for example:

```csv
run_folder,model,label,selected_csv
mymodel_top50_500,mymodel,MyModel,mymodel_selected.csv
```

Then:

```bash
./bench.sh analyze
./bench.sh notebook        # then Run All
```

`native_selected.csv` is the selection the AF3 workflow writes; see
[../af3_pullback_workflow_v2/README.md](../af3_pullback_workflow_v2/README.md).

`bench.sh prepare` always passes `--top50`, so domains outside
`top50_domains.txt` are dropped. For your own cohort add
`--domains-file /abs/path/your_domains.txt`; to sample every domain in the input
CSV, call `prepare.py` directly and leave `--top50` off.
A smoke test before committing a GPU budget: prepare two sequences with
`--samples 20`, submit, download, and run `./bench.sh analyze` on just those.

Sampling needs a Linux GPU and the container; everything else runs on a laptop.
Re-running `analyze` after adding a model only computes the new one.

## Quick start

### 1. Sample a model

`bench.sh` is the front end; it fills in the cohort and sampling settings the
published runs used.

```bash
./bench.sh prepare mymodel /path/to/mymodel_selected.csv \
  --container-image osdf:///path/to/your/bioemu.sif
cd runs/mymodel_top50_500 && condor_submit sample.sub
```

Without `--container-image` it falls back to the staging path this project used,
which is readable only from that account; see [Container](#container).

Extra flags are passed through, so `./bench.sh prepare mymodel in.csv --samples 100`
overrides the default. The equivalent long form is:

```bash
python prepare.py \
  --input /path/to/mymodel_selected.csv \
  --model mymodel \
  --name mymodel_top50_500 \
  --top50 --chunk-size 1 --samples 500
```

`run.sh` in this directory is a different thing: the HTCondor job executable
that `prepare.py` copies into each run directory. You never call it yourself.

Do this once per design model, and once for the native sequences. The native run
is the reference every design is compared against, so it is required.

### 2. Collect the archives

Download the finished `batch_*.tar.gz` into one directory per run:

```
comparisons/
  native_top50_500/batch_*.tar.gz
  mymodel_top50_500/batch_*.tar.gz
  othermodel_top50_500/batch_*.tar.gz
```

```bash
rsync -av "USER@HOST:~/<project>/runs/<run>/outputs/batch_*.tar.gz" \
  comparisons/<run>/
```

Archives are read in place; do not unpack them.

### 3. Analyse

Add one row per run to `model_sources.csv`, then:

```bash
pip install -r requirements-analysis.txt
./bench.sh analyze
./bench.sh notebook                # then Run All
```

`multimodel_results/summary_table.csv` holds mean (Q25-Q75) per model and
metric; `multimodel_results/matched_domain_model.csv` is the per-domain data
behind it.

Adding a model later is cheap: drop its archives in, add its row, re-run
`analyze.py`. Cached ensembles are reused, so only the new run is computed.

---

## Running everything as one DAG on CHTC

`bioemu_dag.sh` runs sampling, analysis and the notebook as a single HTCondor
DAG, for any number of models, entirely on CHTC. Nothing needs installing on
the access point beyond its system Python.

```bash
./bioemu_dag.sh run    models.csv exp1      # build dags/exp1/ and submit it
./bioemu_dag.sh status exp1                 # progress, failed attempts, per-model verdicts
./bioemu_dag.sh submit exp1                 # after a failure: resumes from the rescue DAG
./bioemu_dag.sh prep   models.csv exp1      # build only, to inspect before submitting
```

`models.csv` has one row per model. A row with `selected_csv` is sampled; a row
with `reuse_run` analyses an earlier run's `outputs/` without sampling it again.
Reuse is how to keep one native reference across experiments, since BioEmu
sampling is stochastic. Exactly one row must be `native`. Relative paths are
resolved against the config's directory.

```csv
model,label,selected_csv,reuse_run
native,Native,,/abs/path/dags/exp0/runs/native_top50_500
mymodel,MyModel,mymodel_320_selected.csv,
```

Flags after the name go to `dag_prep.py` (`./dag_prep.py -h` lists them), e.g.
`--samples`, `--min-yield`, `--shard-size`, `--min-samples`, `--excluded-domains`.
`model_sources.csv` for the run is generated from the config inside the
workspace, so it cannot disagree with what was sampled.

### What the DAG does

```
S_<model>_<chunk>   GPU, one per chunk     prepare.py --queue-mode node; RETRY 2.
                                           After the last retry a failure is
                                           recorded in ledger/ and tolerated.
C_<model>           NOOP + collect.sh      fails the model if fewer than
                                           --min-yield of its chunks succeeded;
                                           stages its archives into shards
A_<shard>           CPU, per shard         analyze.py --stage ensembles; starts as
                                           soon as its own model has finished
MERGE               CPU                    analyze.py --stage compare
REPORT              CPU                    benchmark.ipynb, executed headless
```

One node per chunk means a retry costs one GPU job, not a model's whole
cluster. Archives are named `batch_<chunk>.tar.gz`, so a retry replaces the
failed attempt instead of leaving a second archive behind; `analyze.py`
also refuses duplicate sequence IDs and ignores ensembles whose `status.txt` is
not `success`.

CPU jobs run in `docker://python:3.11-slim` and pip-install the pinned
`dag_scripts/*_requirements.txt` into the job sandbox (`--cpu-image` changes it;
an image that already has the packages skips the install).

### Where the results are

```
dags/<name>/analysis/            analyze.py output (ensemble_summary.csv, candidate_vs_native.csv, ...)
dags/<name>/report/              multimodel_results/, benchmark_executed.ipynb and .html
dags/<name>/collect/<run>.txt    per-model yield and failed chunks
dags/<name>/runs/<run>/          prepare.py output, GPU logs and archives
```

A small end-to-end test lives in `test_dag/` (see its README).

## Input format

A CSV with `domain`, `design_id` and `sequence`. One row is one designed
sequence; several candidates per domain are kept and averaged later.

```csv
domain,design_id,sequence
2e1mC02,mymodel_00,GHKKASDLDVLRPTGPELFSLDKRSLERSADEGAESLLVAAEEAVFAVPR
2e1mC02,mymodel_01,...
```

`--model` is a free-text label. It is stored in every archive and decides which
ensembles get compared with which, so give each model its own label and keep it
stable.

### Sequence IDs are reproducible

`prepare.py` builds `{model}__{domain}__{design_id}__r{index:05d}`, where
`index` is the position in the ordered, filtered row list. `--top50` orders the
domains by the cohort file; **candidates within a domain keep the order of your
CSV**. IDs are therefore reproducible as long as both the cohort file and the
input row order are unchanged, which is what re-running an existing comparison
needs. Do not re-sort either between runs you intend to compare.

---

## The domain cohort

`top50_domains.txt` is the list of domains to sample, one per line, in a fixed
order. The file shipped here is the 50 mdCATH domains used for this project,
ordered by MD mobility; replace it with your own list, or point `--domains-file`
elsewhere.

It is a dynamics-enriched selection rather than a random sample, so results on
it should not be read as dataset-wide averages.

An input CSV is allowed to cover only part of the cohort: `prepare.py` reports
the missing domains on stderr and continues, because a domain missing from one
model is handled later by the matched-cohort intersection. Pass
`--require-all-domains` to make it fatal instead.

---

## `model_sources.csv`

The single source of truth for which run folder holds which model:

| column | meaning |
|---|---|
| `run_folder` | directory name under `--archive-dir` |
| `model` | model label used everywhere downstream |
| `label` | display name in tables and plots |
| `selected_csv` | the input file that produced the run |

Edit this file to add or remove a model; nothing is hard-coded per model
anywhere else.

### Why the run folder decides the label

The label inside an archive is whatever `--model` was passed when the run was
prepared. A typo there is invisible afterwards: two runs silently collapse into
one model, one model disappears from the comparison, and the surviving model's
scores shift by however much the foreign ensembles differ. No output looks
wrong.

So `analyze.py` does not take it on trust:

- With `--model-map` (the default, `model_sources.csv`), the run folder decides.
  Any archive whose stored label disagrees is relabelled, counted on stdout, and
  written to `analysis/label_conflicts.csv` so the correction is visible.
- Without a map, one model label reached from two different run folders is a
  fatal error rather than a silent merge.
- A run folder absent from the map is a hard error, so leftover pilots and
  retried duplicates cannot quietly join a comparison. Pass
  `--allow-unmapped-runs` if you really mean to include one.

`analysis/label_audit.csv` lists, per run folder, how many archives and
ensembles it contributed and which labels were stored inside them. Check it once
per dataset: `mapped_model` and `metadata_models` should agree on every row.

---

## Metrics

Computed per ensemble from Ca atoms only, then compared with the native
ensemble of the same domain.

| metric | definition |
|---|---|
| Contact MAE | mean absolute difference in contact probability over all Ca pairs at least 4 positions apart, contact = below 0.8 nm |
| Long-range contact MAE | same, restricted to pairs at least 12 positions apart |
| RMSF MAE (nm) | mean absolute difference in per-residue RMSF, after superposing every frame on a common reference |
| Rg difference (nm) | absolute difference in mean radius of gyration |

Aggregation is candidates within a domain first, then domains within a model, so
a model with five candidates per domain does not outweigh one with a single
candidate. The cohort is the intersection of domains present in **every**
compared model, which makes the comparison paired; adding a model can shrink it.

`pairwise_ca_rmsd_median_nm` summarises the spread inside one sequence's
ensemble. BioEmu samples are independent draws, not a trajectory, so a large
value can mean genuine state coverage or simply unfolding. It is descriptive,
never a score.

### Settings that must match across compared models

`--cutoff 0.8 --sequence-separation 4 --pair-rmsd-n 500`, which are the defaults
here. `analyze.py` records the settings beside every cached result and refuses
to mix results computed with different ones.

---

## Quality control

- BioEmu discards physically invalid structures, so the accepted sample count is
  normally below the number requested. Ensembles below `MIN_SAMPLES = 100`
  accepted structures are dropped, for the design **and** for its native
  reference.
- `EXCLUDED_DOMAINS` in the notebook drops specific domains from every model at
  once, so the cohort stays matched. The two shipped there are the domains that
  failed sampling QC in this project's dataset; set it to your own, or to an
  empty set, for other data.
- `worker.py` loads each ensemble with MDTraj before declaring success. BioEmu
  can exit 0 without writing a usable trajectory, and HTCondor would otherwise
  record that job as successful.
- Notebook section 8 sweeps `MIN_SAMPLES` from 0 to 300 so you can see whether a
  ranking depends on the threshold.

Always report the matched-domain count next to the metrics.

---

## Container

Build it from the recipe in this directory:

```bash
apptainer build bioemu.sif bioemu.def
```

Then stage it somewhere your scheduler can reach and pass that location to
`prepare.py --container-image`. The image is about 6.7 GB, so the recipe is
shipped and the image is not.

The recipe pins the CUDA base image by digest and installs the package versions
in `bioemu.lock`, captured with `pip freeze` from the image the published runs
used. Validate a rebuilt image on a couple of sequences before sampling at
scale.

The published runs span six GPU models, not one, because `sample.sub` asks for
compute capability 8.0 to 9.0 and takes whatever the pool offers:

| GPU | jobs |
|---|---|
| H200 | 1777 |
| L40S | 272 |
| A100-SXM4-80GB | 189 |
| A100-SXM4-40GB | 153 |
| L40 | 79 |
| A100-SXM4-80GB MIG 3g.40gb | 44 |

BioEmu sampling is stochastic, so expect run-to-run variation on top of that;
the comparison is designed around it by averaging candidates within a domain and
domains within a model.

`bioemu.def` pins what the published runs actually ran, read back out of the
image itself:

| | |
|---|---|
| bioemu (package) | 1.3.1 |
| bioemu checkpoint | `bioemu-v1.1`, selected by `worker.py --model_name` |
| torch | 2.7.1+cu126 |
| mdtraj | 1.10.3 (`worker.py` imports it to verify the ensemble) |
| dm-haiku | 0.0.15 |
| numpy | 2.2.6 |

The package version and the checkpoint name are different numbers; `1.3.1` is
the sampler, `bioemu-v1.1` is the weights it loads. Keep the checkpoint, the
structure filtering and the single-sequence A3M policy identical across every
model you intend to compare.

---

## Files

| file | role |
|---|---|
| `bench.sh` | front end: `prepare`, `analyze`, `notebook` |
| `bioemu_dag.sh` | front end for the DAG: `run`, `prep`, `submit`, `status` |
| `dag_prep.py` | builds a DAG workspace from a model config |
| `dag_scripts/` | POST scripts, CPU job scripts and requirement pins the DAG uses |
| `prepare.py` | build one HTCondor run from a selected-sequence CSV |
| `worker.py` | GPU-side sampling for one chunk, with ensemble verification |
| `run.sh` | HTCondor job executable, copied into each run directory |
| `analyze.py` | MDTraj metrics, label cross-check, candidate-vs-native comparison |
| `benchmark.ipynb` | matched cohort, summary table, plots, QC sensitivity |
| `model_sources.csv` | run folder to model mapping |
| `top50_domains.txt` | the ordered domain cohort |
| `requirements-analysis.txt` | CPU-side analysis dependencies |

### `analyze.py` output

| file | contents |
|---|---|
| `ensemble_summary.csv` | one row per sampled ensemble |
| `candidate_vs_native.csv` | one row per design-vs-native comparison |
| `domain_model_summary.csv` | candidates averaged within each (domain, model) |
| `model_summary.csv` | domains averaged within each model |
| `label_audit.csv` | per run folder: archives, ensembles, errors, stored labels |
| `label_conflicts.csv` | written only when a stored label disagreed with the map |
| `failures.csv` | archives and ensembles that could not be analysed |
| `per_sequence/*.npz`, `*.json` | cached per-ensemble vectors and settings |

### `benchmark.ipynb` output

Written to `multimodel_results/`: `summary_table.csv`,
`matched_domain_model.csv`, `model_summary_matched.csv`,
`diversity_domain_matched.csv`, `qc_sensitivity.csv`,
`00_input_archive_audit.csv`, and the figures `01`-`07`.

Filling `AF3_FILES` in the config cell adds the oracle diagnostics:
`af3_oracle_winners.csv`, `af3_oracle_vs_bioemu.csv` (each AF3 winner joined to
its BioEmu metrics on `domain + design_id + sequence`, so design IDs shared
between model versions cannot cross) and `bo5_summary.csv`, which puts
candidate-average, AF3-selected and BioEmu-selected side by side on the matched
cohort. Both selections use the answer to choose, so they are diagnostics, never
the headline.

---

## Validation

Checked end to end on 2026-11-30 against a 10-run, 1184-archive dataset:

- `prepare.py` regenerates the `manifest.csv` and `sample.sub` of previously
  submitted runs byte-for-byte, including runs whose input covers only part of
  the cohort.
- `analyze.py` processed all 1184 archives into 1159 ensembles and 1110
  candidate-vs-native comparisons, correctly isolating 25 archives that carried
  no usable trajectory.
- `benchmark.ipynb` reproduced a previously computed
  `matched_domain_model.csv` exactly: 396 rows, 44 matched domains, 9 models,
  maximum absolute difference 0.0 on every metric column. With `AF3_FILES` set,
  the oracle section produced `bo5_summary.csv` over the same 44 domains.

Two things are **not** covered by that, because neither can run on a laptop:

| | |
|---|---|
| building the image from `bioemu.def` | not validated |
| GPU sampling (`worker.py`, `run.sh`, `sample.sub`) | not re-run since the published runs |

The single check that covers both is worth doing once on a GPU node: sample two
or three sequences with a freshly built image and confirm `analyze.py` reads the
resulting `samples.xtc`. That exercises the dependency set, the model load, the
GPU path and the output format in one go.
