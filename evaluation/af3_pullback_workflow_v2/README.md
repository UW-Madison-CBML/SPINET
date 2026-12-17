# AF3 template-pullback evaluation

Given sequences designed for a domain, how well does AlphaFold3 fold them back
onto the conformational states that domain actually visits?

For each domain we take `k` representative MD conformations ("states"). Each
designed sequence is folded by AF3 once per state, with that state supplied as a
structural template, and the prediction is scored against the state it was
pulled toward. A **decoy** run repeats the evaluation with a structurally
unrelated template, as a control for how much of the recovery comes from
target-specific information rather than from the sequence or the model alone.

The output of this pipeline, `selected/<method>_<T>_selected.csv`, is also the
input to the BioEmu ensemble benchmark.

---

## Before you start

Local side, which is everything except the folding itself:

```bash
pip install -r requirements-analysis.txt
```

It also imports `dynamicmpnn`, which writes the AF3 input JSONs and template
CIFs. It is a separate project, not vendored here:

```bash
git clone https://github.com/Alex-Abrudan/DynamicMPNN.git   # beside this repository
export DYNAMICMPNN_SRC=/path/to/DynamicMPNN/src             # only if it is elsewhere
```

`pipeline.py` looks for `../../../DynamicMPNN/src` by default and refuses to
build if neither that nor `DYNAMICMPNN_SRC` resolves. `pip install -e
/path/to/DynamicMPNN` works too.

For the decoy baseline only, two external binaries:

```bash
conda install -c conda-forge -c bioconda foldseek usalign
```

On the cluster you need an AlphaFold 3 container and the weights. The container
`docker://jennyan527/alphafold3:2026-09` is public and carries the inference code
only; download `af3.bin.zst` yourself from
`https://storage.googleapis.com/alphafold3/af3.bin.zst` (see
[Model weights](#model-weights) for why it is not in this repository).

Inputs are data and are not in the repository. The minimum tree before you
start, with everything else generated:

```
af3_pullback_workflow_v2/
  raw_sequences_csv/mymodel_320.csv   designed sequences, one CSV per method
  split/mdcath_320_0_topology_split.csv   optional, restricts to the test split
  ../full_pca/*.tar.gz                conformations, or your own my_states/
```

`raw_sequences_csv/*.csv` needs a domain column and a sequence column. Window
start/end columns are optional, but must be given together: with them,
candidates are picked across the trajectory by window position; without them,
selection follows source-row order. `select_sequences.py --help` lists the
overrides if your columns are named differently. `methods.csv` already carries
one row per method used in the paper, so those rows show the format.

## Start here

Run everything from this directory, and give external inputs absolute paths:
`run.sh` and `pipeline.py` resolve relative paths against the workflow root.

```bash
cd evaluation/af3_pullback_workflow_v2
```

End to end for one new method. Three steps are manual on purpose and are marked.

```bash
# 0. once per temperature: conformations -> shared_<T>/
#    five PDBs per domain, however you chose them.
#    --export-selected is what lets the native decoy run reuse these sequences.
python build_native_pullback_batch.py \
  --states-dir my_states --temperature 320 \
  --export-selected selected/native_320_selected.csv \
  --out af3_batch_320_native
python prepare_shared_pullback_assets.py \
  --source-batch af3_batch_320_native --temperature 320 \
  --out shared_320 --hardlink-references

# 1. MANUAL: add one row for your method to methods.csv.
#    If you used --states-dir above, also change the native row's
#    builder to native_dir and states_source to my_states, or ./run.sh native
#    will rebuild from a different conformation source than step 0 used.

# 2. select sequences, package them, write the queue file
./run.sh mymodel --through queue

# 3. MANUAL: the cluster round trip
./run.sh plan --method mymodel        # prints the rsync / condor_submit commands
#   ... upload, submit, wait, download into af3_batch_320_mymodel/results ...

# 4. unpack, score, check
./run.sh mymodel --stage unpack
./run.sh mymodel --stage score
./run.sh verify --method mymodel

# 5. compare against everything else already scored
./run.sh summarize --common-domains --out summarized
```

Add `decoy` as the second argument (`./run.sh mymodel decoy`) for the decoy
baseline; it reuses step 2's selection and needs the decoy assets from
[Bootstrapping a new temperature](#bootstrapping-a-new-temperature).

Two things this needs beyond a sequence CSV: the conformations for step 0, and
a `native` run scored the same way to compare against.

The cluster round trip stays manual because it moves gigabytes and submits
hundreds of GPU jobs. The `methods.csv` row stays manual because a model label
has to be declared, not guessed — see
[Why the run folder decides the label](../bioemu_benchmark/README.md#why-the-run-folder-decides-the-label)
for what silent guessing costs.

## Use the driver, not the raw commands

Every path here is a function of three things: temperature, method, and whether
the structures are targets or decoys. Running a method by hand means retyping
its name in about fifteen places, and a typo produces a batch that looks fine
and scores the wrong thing. `pipeline.py` derives the paths instead.

`run.sh` is the front end; the method is the only thing you type.

```bash
./run.sh adflip                 # select, build, queue: everything before the cluster
./run.sh adflip decoy           # same, decoy structures
./run.sh adflip target --stage score --workers 8   # once the results are back
```

`run` stops at `queue` by default, because `unpack` and `score` need results
that only exist after the cluster round trip. Ask for those by name, or with
`--through score` once the results are downloaded.

Anything starting with a subcommand is forwarded to `pipeline.py` unchanged:

```bash
./run.sh plan --method adflip --kind decoy   # print the commands, run nothing
./run.sh verify --method adflip --kind decoy # check this run's inputs/outputs
./run.sh verify                              # check every run in methods.csv
./run.sh status                              # how far did each run get
./run.sh assets --temperature 320            # the one-off shared-asset chain
./run.sh summarize --common-domains --out summarized
```

Set `PYTHON` to choose an interpreter and `DYNAMICMPNN_SRC` if the DynamicMPNN
checkout is not a sibling of this repository.

`push`, `submit` and `pull` touch CHTC, so `run` prints them and does not
execute them. Everything else runs locally.

### Stages

| stage | in | out |
|---|---|---|
| `select` | `raw_sequences_csv/<raw_csv>` | `selected/<method>_<T>_selected.csv` |
| `build` | selected + `shared_<T>/` | `af3_batch_<T>_<tag>/{packages,references,manifests}` |
| `queue` | packages manifest | `manifests/queue_<T>_<tag>.tsv` (headerless) |
| `push` | packages + queue | CHTC run directory |
| `submit` | — | `results/*.tar.gz` on CHTC |
| `pull` | CHTC results | `af3_batch_<T>_<tag>/results` |
| `unpack` | `results/*.tar.gz` | `af3_batch_<T>_<tag>/af3_output` |
| `score` | af3_output + references | `scores/<scores_dir>/` |
| `normalize` | decoy scores + target states | `sequence_state_decoy_normalized.csv` |

`tag` is the method for a target run and `<method>_decoy` for a decoy run. A
decoy run reuses the target run's selection, so `select` is skipped for it.

Two more commands sit outside the per-method chain: `assets` prints the one-off
bootstrap that builds `shared_<T>/`, and `summarize` runs
`summarize_af3_scores.py` across every method that has been scored, building the
`--model NAME=PATH` arguments from `methods.csv` so the labels cannot drift.

### Scoring is the slow stage

Profiling says about two thirds of scoring time is Biopython parsing AF3 output
mmCIF files, and the per-job work is independent, so both scorers take
`--workers` and shard by domain:

| | 1 worker | 8 workers |
|---|---|---|
| decoy, 600 jobs | 97 s | 28 s |
| target, 1000 jobs | 178 s | 50 s |

At full scale that is roughly 52 minutes down to 15 for a 19k-job target run.
Shards are cut from the domain order and concatenated in that order, so the
output is row-for-row identical to a single process; the scoring code itself is
untouched. The driver defaults to `CPU count - 2`.

---

## `methods.csv`

One row per method, and the only place a method is named:

| column | meaning |
|---|---|
| `method` | label used in package IDs, manifests and score rows |
| `temperature` | trajectory temperature, e.g. `320` |
| `raw_csv` | file in `raw_sequences_csv/`; empty for `native` |
| `n_per_domain` | candidates kept per domain by `select_sequences.py` |
| `kinds` | `target` or `target+decoy` |
| `scores_dir` | directory under `scores/` holding the target scores |
| `decoy_scores_dir` | same for the decoy scores |
| `label` | display name |
| `builder` | `fast` for designed sequences; `native_pca` or `native_dir` to read the sequences out of the conformations |
| `states_source` | conformation directory, used only by the native builders |

A `native_*` builder applies to the **target** run only: it reads each domain's
sequence out of its own states and exports them as
`selected/native_<T>_selected.csv`. The native **decoy** run reuses that file and
goes through `build_pullback_batch_fast.py --structure-kind decoy` like every
other method, so the two runs score the same sequences.

`scores_dir` is recorded rather than derived because three historical runs do
not follow the `<method>_scores` convention: `spinet_new_param` wrote to
`latest_spinet_scores` and `spinet_new_1` to `spinet_v1_scores`. New methods
should just use `<method>_scores`.

Adding a method is one row plus:

```bash
python pipeline.py run --method mymodel --through queue
python pipeline.py plan --method mymodel      # copy the CHTC commands
# ... submit, wait, pull ...
python pipeline.py run --method mymodel --stage unpack
python pipeline.py run --method mymodel --stage score
python pipeline.py verify --method mymodel
```

---

## What `verify` checks

Run it before and after every CHTC round trip. It does not need AF3 or a GPU.

**select** — the selected CSV exists, has `domain`/`method`/`sequence`/`design_id`,
and every row carries the expected method label.

**build** — package tarballs on disk match the packages manifest row for row;
the AF3 jobs manifest has exactly `sum(n_af3_jobs)` rows; every job row carries
the expected `method` and `structure_kind`; package IDs start with
`<T>__<tag>__`; `build_failures_*.csv` is empty; `references/` covers every
domain in the jobs manifest and every `reference_pdb` path resolves.

**queue** — the queue file is headerless (a header row is submitted as an extra
job and fails), has one row per package, and every `package_tar` exists.

**pull** — there is one `af3_results_<package_id>.tar.gz` per package; missing
package IDs are listed.

**unpack** — one AF3 fold directory per job manifest row, comparing
case-insensitively and ignoring the `.unpacked` bookkeeping directory. A plain
`find af3_output -maxdepth 1 -type d | wc -l` counts that marker and is always
one too high.

**score** — the score CSVs exist in the canonical `scores/` location, and the
key summary has one row per AF3 job. Scores left behind in
`af3_batch_*/scores/` are reported as a failure, because every downstream
analysis reads `scores/`.

**normalize** — the decoy run's normalized file exists and its target input
exists.

---

## Shared assets

`shared_<T>/` holds the per-(domain, state) template CIFs and reference PDBs
that every method reuses, plus the decoy map and decoy structures. Sharing it is
what makes a new method cheap: only the packages and the AF3 jobs are
per-method.

### What an asset actually is

Per (domain, state): one template mmCIF for AF3, one reference PDB for scoring,
and a pair of index lists aligning the designed sequence to the template. Both
files are derived from a single source PDB, so **the shareable unit is just a
set of PDBs** — you never ship CIFs.

Because the conformations here are MD frames with no missing residues, the two
index lists are the identity mapping, `range(L)`. That is what the pipeline
assumes, and it gives three hard requirements for any conformation you supply:

1. one protein chain per PDB, with no gaps in the residue numbering
2. every state of a domain has the same length and the same sequence
3. the designed sequences for that domain have that same length

The workflow does not require a particular conformation-selection algorithm,
provided the structures satisfy those three requirements. **You do not have to
reproduce our PCA** -- it is only how we picked which five frames to keep;
k-means on a trajectory, even spacing in time, or five NMR models all work.

### Bring your own conformations

`build_native_pullback_batch.py` takes either a directory of PDBs or the PCA
tarballs this project used, and everything after that is the same code:

```bash
python build_native_pullback_batch.py \
  --states-dir my_states --temperature 320 --out af3_batch_320_native
```

```
my_states/
  12asA00/
    state_00.pdb        the file stem becomes the state id
    state_01.pdb
    ...
  1aa7A02/
    ...
```

How you choose the conformations is up to you — k-means on a trajectory, even
spacing in time, five NMR models — as long as the three requirements above hold.
Feeding the same conformations through `--states-dir` and through
`--pca-tar-dir` produces byte-identical packages, so this path is not a
second-class one.

### Bootstrapping a new temperature

```bash
# 1. native batch straight from the conformation tarballs; the native sequence
#    is read out of the states themselves, so there is no --sequences here.
#    Use --states-dir instead to supply your own conformations.
python build_native_pullback_batch.py \
  --pca-tar-dir ../full_pca_<T> --temperature <T> \
  --out af3_batch_<T>_native

# 2. lift the target assets out of it
python prepare_shared_pullback_assets.py \
  --source-batch af3_batch_<T>_native --temperature <T> \
  --out shared_<T> --hardlink-references

# 3. choose one decoy per domain (needs the foldseek binary)
python build_decoy_map_foldseek.py \
  --references-root shared_<T>/references \
  --work-dir shared_<T>/decoys/foldseek_work \
  --out shared_<T>/manifests/decoy_map_<T>.csv \
  --selected-pdb-dir shared_<T>/decoys/selected_pdb \
  --threads 8 --seed 42 --tm-cutoff 0.4

# 4. USalign fallback for domains Foldseek could not place, then validate
python fill_failed_decoys.py --references-root shared_<T>/references \
  --decoy-map shared_<T>/manifests/decoy_map_<T>.csv \
  --failures shared_<T>/manifests/decoy_map_<T>_failures.txt \
  --selected-pdb-dir shared_<T>/decoys/selected_pdb
python validate_decoy_map_foldseek.py \
  --decoy-map shared_<T>/manifests/decoy_map_<T>.csv --tm-cutoff 0.4

# 5. build the decoy assets from that map
python prepare_shared_pullback_assets.py \
  --structure-kind decoy --decoy-map shared_<T>/manifests/decoy_map_<T>.csv \
  --selected-pdb-dir shared_<T>/decoys/selected_pdb \
  --temperature <T> --out shared_<T>
```

Steps 3-5 are only needed for the decoy baseline; the target line works without
them. [README_FOLDSEEK_DECOYS.md](README_FOLDSEEK_DECOYS.md) documents the decoy
protocol, the exact Foldseek settings, why `qtmscore` is the right metric, and
the invariants the map must satisfy.

Both binaries come from conda:

```bash
conda install -c conda-forge -c bioconda foldseek usalign
```

Decoy selection runs in two passes because a decoy has to beat `TM < 0.4`
against **every** state of its target and be no shorter than it, which Foldseek
cannot always satisfy: on the 320 K set it placed 624 of 799 domains and
`fill_failed_decoys.py` recovered all but 2 of the remaining 175 with USalign.
Expect `build_decoy_map_foldseek.py` to exit non-zero with a failure list; that
is the hand-off to the fallback, not an error.

Foldseek is used **only** to choose decoys. Scoring never calls it — TM-score,
lDDT and RMSD all come from `dynamicmpnn.eval.scoring`.

`prepare_shared_pullback_assets.py` has two modes: `--source-batch` lifts assets
out of a batch that already has them, and `--decoy-map` builds decoy assets from
scratch. The second is what you need when you have no decoy batch to lift from.

---

## CHTC

`af3_domain_batch_v2.sub` and `run_af3_domain_batch.sh` are the files that run
on CHTC; keep them identical to `~/AF/template/`. One Condor GPU job folds one
domain, which is `n_sequences x n_states` AF3 jobs inside a single container
invocation.

The container is `docker://jennyan527/alphafold3:2026-09`, a public image on
Docker Hub holding the AlphaFold 3 inference code. It carries no weights.

The submit file takes the queue file as a variable, so the same `.sub` serves
every run:

```bash
condor_submit af3_domain_batch_v2.sub queue_file=manifests/queue_320_adflip.tsv
```

A healthy job prints `Input JSON count` equal to sequences x states for that
domain and `Template CIF count` equal to the number of states.

### Model weights

Download `af3.bin.zst` (about 1 GB) yourself:

```
https://storage.googleapis.com/alphafold3/af3.bin.zst
```

It is **not** in this repository and must not be: the
[AlphaFold 3 Model Parameters Terms of Use](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md)
say you "must not publish or share AlphaFold 3 model parameters". Everyone
obtains them from Google directly. The container image carries only the
inference code.

`pipeline.py plan` copies the weights into each run directory, which is what the
published runs did. Symlinking to a single shared copy works too and saves a
gigabyte per run.

### `dynamicmpnn` on the import path

`build_pullback_batch_fast.py` imports `dynamicmpnn.eval` to write the AF3 JSONs
and template CIFs. It is normally a sibling checkout rather than an installed
package, so `pipeline.py` adds it to `PYTHONPATH` for you: it uses
`DYNAMICMPNN_SRC` if set, otherwise `../../../DynamicMPNN/src` next to this
repository, and refuses to run `build` if neither resolves.

Do not upload `references/`. They stay local and are only needed for scoring.

---

## Files

| file | role |
|---|---|
| `run.sh` | front end: `./run.sh METHOD [target\|decoy]` |
| `pipeline.py` | driver: `plan`, `run`, `verify`, `status`, `assets`, `summarize` |
| `methods.csv` | method registry |
| `select_sequences.py` | raw predictions to a standardised selection |
| `build_native_pullback_batch.py` | conformation tarballs to the native batch (asset bootstrap) |
| `prepare_shared_pullback_assets.py` | build `shared_<T>/`, from a batch or from a decoy map |
| `build_decoy_map_foldseek.py` | pick one structurally unrelated decoy per domain |
| `fill_failed_decoys.py` | USalign fallback for domains Foldseek could not place |
| `validate_decoy_map_foldseek.py` | check the decoy map's invariants |
| `validate_merged_decoy_map.py` | check a map merged from several sources |
| `build_pullback_batch.py` | original one-shot builder, kept for the bootstrap path |
| `build_pullback_batch_fast.py` | selection + assets to AF3 packages |
| `make_condor_queue.py` | headerless queue file from the packages manifest |
| `unpack_af3_results.py` | unpack `results/*.tar.gz` |
| `score_pullback_batch.py` | score a target run |
| `score_decoy_pullback_batch.py` | score a decoy run |
| `normalize_target_by_decoy.py` | target states normalised by the decoy baseline |
| `summarize_af3_scores.py` | cross-method summary tables |
| `af3_domain_batch_v2.sub`, `run_af3_domain_batch.sh` | the CHTC side |

Everything else in this directory is data and is gitignored: `raw_sequences_csv/`
(model predictions in), `selected/`, `split/`, `shared_<T>/`, `af3_batch_*/` and
`scores/`.

---

## Notebooks

The three notebooks are committed **without their stored outputs**, so a fresh
clone shows code and prose but no tables or figures. Run All regenerates
everything; each needs only the CSVs under `scores/`, no GPU.

| notebook | what it is for | writes to |
|---|---|---|
| `af3_all_scores_summary.ipynb` | every scored method side by side, median (IQR) and mean ± SD, with the SPINET versions labelled | `analysis_tables/all_scores_summary/` |
| `af3_pullback_generic_multimethod_analysis_v2.ipynb` | the manuscript tables: paper protocol, decoy specificity, native-normalised and worst-state summaries | `analysis_tables/` |
| `af3_spinet_vs_native_analysis.ipynb` | SPINET against the native baseline at 320 K, figures only | figures inline |

Between them they produce:

```
analysis_tables/
  combined_paper_table.csv          full_median_iqr.csv
  common_domains.csv                full_mean_sd.csv
  decoy_specificity_main.csv        full_summary_statistics.csv
  decoy_specificity_supplement.csv  native_normalized_summary.csv
  raw_decoy_supplement.csv          worst_state_summary.csv
  native_tm_gt_0.5_{mean_sd,median_iqr}.csv
  native_tm_gt_0.7_{mean_sd,median_iqr}.csv
  all_scores_summary/
    main_median_iqr.csv             main_mean_std.csv
    main_common_median_iqr.csv      paper_protocol_median_iqr.csv
    spinet_versions_median_iqr.csv  paired_comparisons.csv
    decoy_raw_median_iqr.csv        decoy_ratio_median_iqr.csv
    all_stats_long.csv              diagnostics.csv
```

`analysis_tables/` is gitignored, like the rest of the generated data.
`pipeline.py summarize` covers the same ground non-interactively and writes
`summary_table.csv`, `summary_table.md`, `domain_mean_scores.csv`,
`tm_selected_candidates.csv` and `diagnostics.csv`.

## Validation

Every stage was run against the data behind the published results and compared
to it, rather than only inspected:

| stage | check |
|---|---|
| `select` | 17 of 18 selections regenerate byte-for-byte; the 18th predates two metadata columns and has identical sequences |
| `build` | assets from the conformation tarballs match the published `references/` and template CIFs byte-for-byte; `--states-dir` and `--pca-tar-dir` produce byte-identical packages |
| `queue` | regenerated queue file byte-identical, 796 rows |
| `score` (target) | 1000 rows, every column identical to the published scores |
| `score` (decoy) | all 2314 jobs; every column identical except the two that record absolute paths |
| `normalize` | byte-identical |
| `--workers` | parallel output byte-identical to serial, for both scorers |
| decoy assets | 57 of 57 domains identical to the published assets |
| decoy map | `build_decoy_map_foldseek.py` and the USalign fallback both run; `validate_decoy_map_foldseek.py` passes |
| native target to decoy | one build of each: same sequences, `structure_kind` target and decoy respectively |
| CHTC | run directory, queue filename and template files checked against the cluster; `rsync --dry-run` resolves |
| `verify` | 31 of 31 registered runs clean |

AF3 itself was not re-run: the comparisons above reuse the predictions from the
published runs, which is what makes them exact.

## Score outputs

A target run writes `all_af3_samples.csv` (one row per AF3 sample),
`sequence_state_summary.csv` (one row per sequence x state),
`sequence_summary.csv` (one row per sequence) and `domain_summary.csv`.

A decoy run writes `all_af3_samples.csv` and `sequence_decoy_summary.csv`, and
`normalize` adds `sequence_state_decoy_normalized.csv`.

`normalize` must pair a method with **its own** decoy run. Crossing methods
there produces a plausible-looking file that means nothing; the driver builds
both paths from the same method so it cannot happen.
