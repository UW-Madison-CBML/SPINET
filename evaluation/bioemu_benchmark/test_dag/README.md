# DAG test input

A small end-to-end check of `bioemu_dag.sh`. The sequences are DynamicMPNN
designs for three short cohort domains (50-51 residues). The "native" here is
just one of those designs, so the numbers mean nothing; the point is that every
node of the DAG runs.

- `native`: 1 sequence per domain (3 GPU jobs)
- `testmodel`: 2 candidates per domain (6 GPU jobs)
- `reused`: the single archive from `../test_pipeline/runs/testmodel`, analysed
  without sampling, to exercise `reuse_run` and the label cross-check

```bash
./bioemu_dag.sh run test_dag/models.csv dagtest --samples 50 --shard-size 2 \
    --min-samples 0 --excluded-domains ''
./bioemu_dag.sh status dagtest
```
