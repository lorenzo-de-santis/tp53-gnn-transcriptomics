# Submission Validation

Validation was performed on 23 July 2026 before the first GitHub publication.

## Public repository check (24 December 2026)

- The four grouped-split regression tests passed in a clean Python 3.11 environment
  using `requirements-ci.txt`.
- The synthetic CPU smoke test completed both grouped folds with the identity
  model in a separate Python 3.12 environment. Synthetic scores are not scientific results.
- All 65 selected tracked files were checked for broken relative Markdown links,
  personal absolute paths, credentials, and oversized files; none were found.
- The reported real-data benchmark was not rerun as part of this publication check.

## Passed checks

- All Python files compile successfully.
- All 4 leakage regression tests pass.
- The synthetic generator creates a schema-compatible table:
  320 cells, 40 cell lines, and 24 demo genes.
- The final benchmark runner completes an end-to-end CPU smoke run on the
  synthetic table:
  2 group-disjoint folds, train-only graph construction, model training,
  line-level evaluation, and result serialization.
- All tracked JSON configuration and result files parse successfully.
- All relative Markdown links resolve.
- No embedded user-home, cluster-home, Windows-drive, or Google Drive paths
  remain in tracked text files.
- No likely API keys, passwords, private keys, or GitHub tokens were found.
- No file exceeds 10 MB; the full repository is approximately 7 MB.
- Raw data, checkpoints, caches, logs, generated demo outputs, and local
  environment files are ignored.

## Smoke command

```bash
python scripts/make_demo_data.py --out /tmp/demo_tp53_submission.tsv.gz

python scripts/run_binary_strong.py \
  --data /tmp/demo_tp53_submission.tsv.gz \
  --task binary \
  --group-col canonical_cell_line \
  --models identity_gnn \
  --no-xgboost \
  --device cpu \
  --smoke \
  --outdir /tmp/tp53_submission_smoke
```

The synthetic metrics are intentionally not reported because they have no
biological interpretation.
