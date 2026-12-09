# Retrieval study reproduction files
The original version-8 Kaggle notebook and its raw output are public at https://www.kaggle.com/code/markusmanov/looped-transformers/output?scriptVersionId=378449197 .
This package contains synthetic prompts, gold identifiers, generated answers, prompt-level scores, and analysis code for the separate single-chain Nanbeige and competing-chain experiments. The original Kaggle Ouro scores and its derived FLOP table are included for comparison.

## Reproduce from saved responses (no GPU required)
Install Python with numpy, pandas, matplotlib, scipy. Keep the folder structure, unzip, and run from the package root:
python retrieval-workshop/analysis.py
python retrieval-workshop/distractors/analyze.py
python retrieval-workshop/distractors/qwen_compare.py
python retrieval-workshop/distractors/extension/analyze.py

The last script combines the 24 pilot prompts with 168 new prompts. IDs 0--23 are the pilot, IDs 24--191 are new. Each of three target positions occurs 64 times in total. The primary score is first-line target recall (four names), set to zero if any wrong-chain name is mentioned. The same prompt is used for all three conditions. Confidence intervals resample pairs within target position. Model intervals are marginal; difference intervals use the same indices for both models. Read the printed fresh-only estimates for a check on the original pilot. The independent Nanbeige single-chain result uses 24 prompts and two complete vs three complete passes (NF4).

## Optional inference
Original weights need to be available locally for code paths that use local_files_only. Install CUDA-enabled PyTorch, transformers==4.57.1, accelerate and bitsandbytes for the Nanbeige NF4 condition. Model repository IDs and exact revisions are in each runner. Use a working copy because the runners write their outputs to the same relative paths.
python nanbeige-variable-tracking/run.py --notebook-subset
python retrieval-workshop/ouro.py --distractors
python retrieval-workshop/distractors/qwen.py
python retrieval-workshop/ouro.py --extension
python retrieval-workshop/distractors/qwen.py --extension

The saved prompts are the inputs used for the paper. make_prompts.py --extension regenerates the expansion (seeds in source). Generation: greedy, up to 32 tokens, first nonempty line scored, scored case-insensitively. Ouro prompt lengths are 514 tokens in this task; Qwen lengths are recorded per item. The original Kaggle sweep used nominal target lengths. No model weights or externally supplied user data are distributed.

## Original Kaggle analysis
Run python experiment-audit/verify-original.py to reproduce the 189 paired comparisons, including the pooled three-to-four and four-to-five tests. archive-prefill-flops.csv contains the original per-length estimates. To regenerate those estimates, run python retrieval-workshop/archive_flops.py with the Ouro config cached as indicated in its first lines.

## Companion inference environment
torch 2.14.1+cu130, transformers 4.57.1, accelerate 1.16.0, bitsandbytes 0.50.2, numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, matplotlib 3.11.2. Hardware and kernel choices can affect greedy decoding. The saved outputs let you recompute the exact reported scores regardless of GPU.

## Comparing the experiments on shared target chains
Run `python retrieval-workshop/matched_tasks.py` from the repository root. This retrospective comparison applies the original first-line target recall rule to both tasks. Each contrast pairs the same target chains across conditions. The script produces matched-task-scores.csv and matched-task-contrasts.csv. The three interaction tests use Holm correction. This addition is available in the repository and its commit source archive.
## Multi-hop reading on HotpotQA
[Experiment data and reproduction instructions](retrieval-workshop/hotpot/README.md) are provided separately for the 13 complete LongBench HotpotQA prompts in the original length range. The earlier synthetic distractor-chain results remain available as historical data.
