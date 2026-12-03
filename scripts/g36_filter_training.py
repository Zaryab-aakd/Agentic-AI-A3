"""Exclude rows that share user text with the released evaluation sessions."""
import argparse
from pathlib import Path

from harness.common import question_hash, read_jsonl, write_jsonl
from harness.leakage_check import candidates, user_texts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("holdouts", nargs="+", type=Path)
    args = parser.parse_args()
    if args.output.resolve() in {path.resolve() for path in [args.training, *args.holdouts]}:
        parser.error("output must be separate from the training and holdout inputs")

    held_out = {
        question_hash(turn["user"])
        for path in args.holdouts
        for session in read_jsonl(path)
        for turn in session["turns"]
    }
    rows = read_jsonl(args.training)
    clean = [
        row for row in rows
        if all(question_hash(candidate) not in held_out
               for text in user_texts(row) for candidate in candidates(text))
    ]
    if not clean:
        parser.error("no training examples remain after filtering")
    write_jsonl(args.output, clean)
    print(f"Read {len(rows)} examples, excluded {len(rows) - len(clean)}, kept {len(clean)}.")


if __name__ == "__main__":
    main()
