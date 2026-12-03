"""Verify completed G36 runs without modifying evaluator outputs."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from harness.answer import SYSTEM_PROMPT
from harness.common import ROOT, config_hash, file_hash, load_config, read_jsonl, sha256_text
from harness.trace_export import check_file

VERSIONS = ("M0+A0", "M1+A0", "M0+A1", "M1+A1")


def verify_run(stem, version, seed, split, expected, cfg, adapter_hash, corpus_hash):
    result_dir = ROOT / cfg["paths"]["results_dir"]

    manifest = json.loads((result_dir / f"{stem}.json").read_text())
    required = {
        "group_id": "G36", "backend": "hf", "config": version, "seed": seed, "split": split,
        "config_hash": config_hash(cfg), "prompt_hash": sha256_text(SYSTEM_PROMPT)[:12],
        "corpus_hash": corpus_hash, "adapter_hash": adapter_hash if version.endswith("A1") else "none",
    }
    if any(manifest.get(key) != value for key, value in required.items()):
        raise ValueError("manifest has an unexpected backend, configuration, or input hash")
    if manifest.get("n_sessions") != len({sid for sid, _ in expected}):
        raise ValueError("session count mismatch")

    predictions = read_jsonl(result_dir / f"{stem}.pred.jsonl")
    actual = [(row["session_id"], row["turn"]) for row in predictions]
    if actual != expected:
        raise ValueError(f"expected {len(expected)} ordered predictions, got {len(actual)}")

    trace = ROOT / cfg["paths"]["traces_dir"] / f"{manifest['run_id']}.jsonl"
    spans, errors = check_file(trace)
    if errors:
        raise ValueError(errors[0])
    roots = [span["attributes"] for span in spans if span["name"] == "turn"]
    if [(a["session_id"], a["turn"]) for a in roots] != expected:
        raise ValueError("trace turns do not match predictions")
    if any(row["answer"] != root["answer"] for row, root in zip(predictions, roots)):
        raise ValueError("answers differ between predictions and traces")
    if split == "dev" and (not manifest.get("summary") or not (result_dir / f"{stem}.csv").is_file()):
        raise ValueError("dev summary or scores are missing")
    return trace.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("secret", type=Path)
    parser.add_argument("--resume", action="store_true", help="run missing or invalid seeds with the fixed harness")
    args = parser.parse_args()
    cfg = load_config()
    adapter_hash = file_hash(args.adapter)
    corpus_hash = file_hash(ROOT / cfg["paths"]["corpus_dir"])
    sources = {"test": args.secret, "dev": ROOT / cfg["paths"]["data_dir"] / "dev.jsonl"}
    failures = 0
    for split, source in sources.items():
        expected = [(s["session_id"], index) for s in read_jsonl(source)
                    for index in range(1, len(s["turns"]) + 1)]
        for version in VERSIONS:
            for seed in cfg["seeds"]:
                stem = f"G36_{version}_{split}_s{seed}"
                try:
                    trace = verify_run(stem, version, seed, split, expected, cfg, adapter_hash, corpus_hash)
                except (OSError, KeyError, ValueError) as error:
                    print(f"PENDING/INVALID {stem}: {error}", flush=True)
                    if not args.resume:
                        failures += 1
                        continue
                    memory, adapter = version.split("+")
                    command = [sys.executable, "-m", "harness.evaluate", "--group", "G36",
                               "--memory", memory, "--adapter", adapter, "--split", split,
                               "--questions", str(source.resolve()), "--seed", str(seed), "--backend", "hf"]
                    if adapter == "A1":
                        command += ["--adapter-path", str(args.adapter.resolve())]
                    subprocess.run(command, cwd=ROOT, check=True)
                    trace = verify_run(stem, version, seed, split, expected, cfg, adapter_hash, corpus_hash)
                print(f"OK {stem}: {len(expected)} predictions and matching trace {trace}", flush=True)
    if failures:
        raise SystemExit(f"{failures} of 24 runs are pending or invalid.")
    print("All 24 G36 runs and traces passed verification.")


if __name__ == "__main__":
    main()
