# G36 deviations

## Additional training exclusion

The fixed harness files, maximum example count, model, seeds and training hyperparameters are unchanged. The starter built 1,851 SFT rows from the official train split and returned a passing leakage result. Its leakage checker exempts text also present in the official train split.

A separate exact normalized comparison against released test user turns found matches in 505 current training prompts and 1,000 carried user-turn occurrences. These counts can refer to the same row. To prevent the matched text from entering SFT, G36 removed all 506 affected rows, leaving 1,345 official training examples. The held-out user text was used only to compute exclusion hashes. The remaining file passed the official checker and a second exact-match pass. No test answers were supplied or inferred for training.

## Colab T4 training compatibility

The Colab software stack passed BF16 adapter gradients to a CUDA gradient-scaler operation that the T4 does not implement. The retry casts trainable adapter weights to FP32, retaining the existing NF4 base and FP16 compute. The installed training API ignored the starter's warmup ratio argument, so the notebook passes the equivalent integer step count to the scheduler. The fixed harness settings are unchanged.

## Transformers runtime compatibility

The Colab training environment installed Transformers 5.22.1, TRL 0.29.1 and PEFT 0.21.2. Training completed on that environment. Its tokenizer defaults returned a dictionary-like batch from the fixed evaluator where the harness expected a tensor. The real evaluation therefore uses isolated Transformers 4.57.x and matching PEFT, tokenizers and Hub libraries, preserving the trained adapter and fixed harness. A one-session M1+A1 smoke probe passed before restarting the official evaluations.

Verified inference packages: Transformers 4.57.6, PEFT 0.18.1, Hugging Face Hub 0.36.2, tokenizers 0.22.2, PyTorch 2.14.1+cu130, bitsandbytes 0.50.2, Accelerate 1.15.0 and LangGraph 1.2.19.
