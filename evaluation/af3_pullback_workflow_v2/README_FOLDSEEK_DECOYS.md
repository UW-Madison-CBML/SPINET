# Foldseek ensemble-level decoy selection

This replaces the earlier US-align implementation.

## Why Foldseek?

DynamicMPNN's current repository contains a Foldseek TM-score pipeline that explicitly replaces its older US-align/TMalign/qTMclust machinery for large-scale structural comparison.

The important Foldseek settings are kept the same here:

```text
foldseek createdb ...
foldseek search ... \
  --alignment-type 1 \
  -e inf \
  --max-seqs 10000 \
  -s 9.5 \
  -a
foldseek convertalis ... \
  --format-output query,target,alntmscore,qtmscore,ttmscore
```

`--alignment-type 1` is Foldseek's TM-align scoring mode.

## Protocol

DynamicMPNN:
- random structurally dissimilar decoy
- TM-score < 0.4
- decoy normalization in AF3

Our only conceptual adaptation:
- one target domain has five PCA representative conformations;
- we use **one decoy per domain**;
- that decoy must have `qtmscore < 0.4` against **all five** target states.

For domain `A`:

```text
TM(X0, D) < 0.4
TM(X1, D) < 0.4
TM(X2, D) < 0.4
TM(X3, D) < 0.4
TM(X4, D) < 0.4
```

The same fixed decoy is then reused across all model comparisons for that domain.

## Why `qtmscore`?

We call Foldseek with:

```text
query  = target PCA state
target = candidate decoy
```

and use `qtmscore`, i.e. the TM-score normalized by the **query/target-PCA-state length**.

This lets the decoy structure be longer than the target while preserving the DynamicMPNN-style template-index compatibility requirement that the decoy contain enough residues.

We do NOT add:
- exact-length matching
- CATH topology exclusion
- CATH homology exclusion

because those would be extra protocol design choices not required by DynamicMPNN's decoy definition.

---

# Directory layout

Recommended:

```text
workflow/
├── shared_320/
│   ├── references/
│   │   ├── 12asA00/
│   │   │   ├── 12asA00__state_00__target.pdb
│   │   │   ├── 12asA00__state_01__target.pdb
│   │   │   ├── 12asA00__state_02__target.pdb
│   │   │   ├── 12asA00__state_03__target.pdb
│   │   │   └── 12asA00__state_04__target.pdb
│   │   └── ...
│   │
│   ├── decoys/
│   │   ├── foldseek_work/
│   │   │   ├── structures/
│   │   │   ├── foldseek_allvsall.tsv
│   │   │   └── ...
│   │   └── selected_pdb/
│   │
│   └── manifests/
│       └── decoy_map_320.csv
│
├── build_decoy_map_foldseek.py
└── validate_decoy_map_foldseek.py
```

# 1. Check Foldseek

```bash
which foldseek
foldseek version
```

If it is not in `PATH`, use the full executable path.

# 2. Build the decoy map

```bash
python build_decoy_map_foldseek.py \
  --references-root shared_320/references \
  --work-dir shared_320/decoys/foldseek_work \
  --out shared_320/manifests/decoy_map_320.csv \
  --selected-pdb-dir shared_320/decoys/selected_pdb \
  --foldseek /path/to/foldseek \
  --threads 8 \
  --seed 42 \
  --tm-cutoff 0.4
```

If `foldseek` is already on `PATH`:

```bash
python build_decoy_map_foldseek.py \
  --references-root shared_320/references \
  --work-dir shared_320/decoys/foldseek_work \
  --out shared_320/manifests/decoy_map_320.csv \
  --selected-pdb-dir shared_320/decoys/selected_pdb \
  --threads 8 \
  --seed 42 \
  --tm-cutoff 0.4
```

The first run builds the all-vs-all Foldseek result. If you later want to rerun only random decoy selection without recomputing Foldseek:

```bash
python build_decoy_map_foldseek.py \
  --references-root shared_320/references \
  --work-dir shared_320/decoys/foldseek_work \
  --out shared_320/manifests/decoy_map_320.csv \
  --selected-pdb-dir shared_320/decoys/selected_pdb \
  --seed 42 \
  --tm-cutoff 0.4 \
  --reuse-foldseek
```

# 3. Validate

```bash
python validate_decoy_map_foldseek.py \
  --decoy-map shared_320/manifests/decoy_map_320.csv \
  --tm-cutoff 0.4
```

If the expected common benchmark has 791 domains:

```bash
python validate_decoy_map_foldseek.py \
  --decoy-map shared_320/manifests/decoy_map_320.csv \
  --tm-cutoff 0.4 \
  --expected-domains 791
```

Do not hard-code 791 if the `references/` pool currently contains 799 domains; use the actual intended benchmark set.

# Output manifest

`decoy_map_320.csv` contains:

```text
target_domain
decoy_domain
decoy_state
decoy_pdb
target_length
decoy_length
tm_state_00
tm_state_01
tm_state_02
tm_state_03
tm_state_04
max_target_decoy_tm
n_candidate_domains_tried
seed
tm_cutoff
tm_metric
foldseek_alignment_type
```

Required invariants:

```python
target_domain != decoy_domain
decoy_length >= target_length
max_target_decoy_tm < 0.4
tm_metric == "Foldseek qtmscore"
```

# Important: candidate pool

Start from the existing PCA-selected 320 K structures.

That means the Foldseek candidate pool is the same preprocessed structural representation already used by the pullback benchmark. The full ResearchDrive 320 K HDF5 is unnecessary unless the current PCA pool fails to provide valid decoys for some domains.

# Next AF3 step

This script only selects the decoy.

After selection, the AF3 packaging logic should follow DynamicMPNN:

```text
same designed sequence S

target:
AF3(S, Xk) -> score against Xk

ensemble decoy:
AF3(S, D) -> score against D
```

Because we use one `D` for the domain, each sequence requires only **one extra decoy AF3 run**, not five.

For each target state, the same decoy metrics can then be used in the target/decoy normalization:

```text
TM_norm(k)    = TM_target(k) / TM_decoy
lDDT_norm(k)  = lDDT_target(k) / lDDT_decoy
RMSD_norm(k)  = RMSD_target(k) / RMSD_decoy
pLDDT_norm(k) = pLDDT_target(k) / pLDDT_decoy
```

This preserves DynamicMPNN's target/decoy ratio convention while adapting the negative control from state-level to ensemble/domain-level.
