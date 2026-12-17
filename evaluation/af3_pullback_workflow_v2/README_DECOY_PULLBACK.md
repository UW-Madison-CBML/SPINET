# Decoy pullback

Superseded by [README.md](README.md). A decoy run is not a separate script: it
is the same builder with `--structure-kind decoy`, which the driver passes for
you.

```bash
python pipeline.py plan --method <method> --kind decoy
```

This file previously called `build_decoy_pullback_batch.py`, which does not
exist. The builder is `build_pullback_batch_fast.py --structure-kind decoy`.

A decoy run reuses the target run's `selected/<method>_<T>_selected.csv`, so the
only difference is which template each AF3 job receives: the real state for a
target run, a structurally unrelated domain's state for a decoy run. The decoy
assignment itself lives in `shared_<T>/manifests/decoy_map_<T>.csv` and is
shared by every method, so all methods are compared against the same decoys.
