# AF3 Pullback Workflow v2

Superseded by [README.md](README.md), which documents the same workflow through
`pipeline.py` and keeps the paths consistent automatically.

This file previously listed the raw commands with the method name typed in by
hand. It contained three errors that the driver now makes impossible:

- it called `build_pullback_batch.py`, which no longer exists; the builder is
  `build_pullback_batch_fast.py`
- its `normalize_target_by_decoy.py` example paired one method's target states
  with a different method's decoy baseline
- it sent score output to `af3_batch_*/scores`, while every downstream analysis
  reads `scores/<method>_scores`

To see the exact commands for a run, including the CHTC steps:

```bash
python pipeline.py plan --method <method> --kind <target|decoy>
```
