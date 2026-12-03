# QanoonArena — G36

Public code for AI-4016 Assignment 3. G36 uses M1 rolling summary memory
and A1 QLoRA supervised fine-tuning.

The course-provided law corpus, dataset splits, held-out questions,
predictions, raw traces, and the adapter weights are distributed separately
through course-authorized channels. To reproduce the experiments, restore
the instructor-provided corpus and data under the original harness paths
before running the commands.

## Reproduce with authorized inputs

1. Install the training dependencies and restore the original course data.
2. Use the A1 notebook to create the adapter. Its filtering stage uses held-out
   user text only as an exclusion list.
3. Evaluate with the pinned harness and seeds 13, 42 and 2026. Run from the
   repository root with the adapter and privately supplied test file:

   ~~~bash
   bash scripts/run_g36_final.sh /private/path/adapters/a1 /private/path/secret_test_questions.jsonl
   bash scripts/run_g36_ablation.sh /private/path/adapters/a1
   python -m scripts.verify_g36_runs /private/path/adapters/a1 /private/path/secret_test_questions.jsonl
   ~~~

4. With the authorized corpus and smoke set present, run the local 30-session
   regression check:

   ~~~bash
   python -m harness.smoke --group G36 --memory M1 --adapter A0 --backend mock
   ~~~

The results archives, trace bundles, report, and trained weights accompany
the private course submission. See DEVIATIONS.md for dependency pins.
