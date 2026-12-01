# Fill failed decoys

Use this after the Foldseek selector produced 623 successes and 175 failures.

## Run

```bash
python fill_failed_decoys.py \
  --references-root shared_320/references \
  --decoy-map shared_320/manifests/decoy_map_320.csv \
  --failures shared_320/manifests/decoy_map_320_failures.txt \
  --selected-pdb-dir shared_320/decoys/selected_pdb \
  --usalign /path/to/USalign \
  --seed 42 \
  --tm-cutoff 0.4
```

If `USalign` is on PATH, omit the `--usalign` argument.

The script:
- preserves the 623 existing Foldseek rows;
- fills only the failed domains;
- uses direct pairwise target-normalized US-align TM-score;
- accepts one decoy/domain only if TM < 0.4 to all five PCA states;
- backs up the original CSV before overwriting it.

## Validate

```bash
python validate_merged_decoy_map.py \
  --decoy-map shared_320/manifests/decoy_map_320.csv \
  --tm-cutoff 0.4 \
  --expected-domains 798
```

Expected:

```text
Rows: 798
Unique target domains: 798
Errors: 0
PASS
```

`4wcgA00` is not part of this 798-domain five-state set because its PCA references currently contain only states 0–3.
