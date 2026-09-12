# label-balance-audit

Label Balance Auditor scans JSONL classification files for rare labels and for texts that appear under conflicting labels. It uses only the Python standard library and can emit a short text summary or JSON for downstream checks.

Audit a training file with a minimum class count of 20:

```sh
python labelaudit.py train.jsonl --min-count 20
```

Exit code 1 is returned with `--fail-on-rare` or `--fail-on-conflicts`; malformed input exits 2.
