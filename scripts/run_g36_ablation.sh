#!/usr/bin/env bash
# Compare the 768-token summary with shorter 256-token storage on practice data.
set -euo pipefail
adapter=${1:?provide the trained A1 adapter path}
test -f "$adapter/adapter_config.json"
questions=harness/data/dev.jsonl

python -m harness.evaluate --group G36 --memory M0 --adapter A0 \
  --split dev-ablation --questions "$questions" --all-seeds --backend hf
python - "$adapter" "$questions" <<'PY'
import sys
from agent.memory.m1_summary import SummaryMemory
from harness.evaluate import main

SummaryMemory.storage_tokens = 256
main(["--group", "G36", "--memory", "M1", "--adapter", "A1",
      "--adapter-path", sys.argv[1], "--split", "dev-ablation", "--questions", sys.argv[2],
      "--all-seeds", "--backend", "hf"])
PY
python -m harness.trace_export --group G36 --split dev-ablation
