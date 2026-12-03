#!/usr/bin/env bash
# Run from the repository root. An optional secret file enables the test runs.
set -euo pipefail
adapter=${1:?provide the trained A1 adapter path}
test_file=${2:-}
test -f "$adapter/adapter_config.json"

if [[ -n "$test_file" ]]; then
  test -s "$test_file"
  for memory in M0 M1; do
    python -m harness.evaluate --group G36 --memory "$memory" --adapter A0 \
      --split test --questions "$test_file" --all-seeds --backend hf
    python -m harness.evaluate --group G36 --memory "$memory" --adapter A1 \
      --adapter-path "$adapter" --split test --questions "$test_file" --all-seeds --backend hf
  done
  python -m harness.trace_export --group G36 --split test
fi

bash scripts/run_all.sh G36 M1 A1 "$adapter"
python -m harness.trace_export --group G36 --split dev
mkdir -p report
python -m harness.summarize --group G36 --split dev --latex > report/table_2x2.tex
python scripts/g36_dashboard.py
