# Wikipedia multi-hop reading evaluation

All 13 eligible items from the 200-item English HotpotQA split of LongBench v1 were used. The complete published prompt (instructions, passages, question, answer cue) had to be 512–5,792 tokens for **both** released tokenizers, with no added special tokens. There was no truncation, padding, answer-based selection, or resampling to balance lengths. Eight questions exceeded 4,096 tokens for both models. This is a length-selected subset, not a full LongBench score.

The original questions and Wikipedia contexts are available in the [pinned LongBench release](https://huggingface.co/datasets/zai-org/LongBench/tree/5e628be450b7e67fb7ae6e201bd6d8f7056f7672). The script uses the [published prompt and output budget](https://github.com/THUDM/LongBench/tree/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/config). Every setting received the same raw text. Greedy decoding stopped at EOS or 32 new tokens. Full completions were scored without selecting an answer line. Published base checkpoints were evaluated in float16 without chat templates or fine-tuning.

Run on a CUDA machine with Python, torch, transformers, accelerate, tokenizers and NumPy. The recorded versions were torch 2.14.1+cu130, transformers 4.57.1, accelerate 1.16.0, tokenizers 0.22.2 and NumPy 2.5.5. The scripts write next to themselves.

```sh
python run.py data.zip
python analyze.py
```

To run fresh inference in a new directory, copy the two scripts there before running. Otherwise the runner resumes from existing prediction records. To verify the reported scores without model weights or a GPU, run only the second command next to the released predictions.

On the 8 GB laptop GPU, the later Ouro runs used `--reserve-cache` with the CUDA asynchronous allocator. This reserves space for the generated tokens and keeps keys and values in float16. Before resuming, we decoded one previously completed long four-pass question with each cache and checked that every generated token ID matched. Records with `reserved_cache: true` used the reserved cache. Earlier records used the released model's default cache. Use `python figure.py` with Matplotlib to regenerate the compute plot.

Rows are joined by the original LongBench item ID. Each prediction includes the decoded text, generated token IDs, reference answers, model, pass count and input-token count. The main outcome is maximum normalized token-overlap F1 across reference answers, using the [LongBench English QA metric](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/metrics.py). The exact-match count is descriptive. Confidence intervals are paired question-level percentile bootstraps (20,000 draws, seed 614278). Four two-sided paired sign-flip tests enumerate every sign assignment of the nonzero question differences. Holm adjustment covers the two model comparisons and the two adjacent-depth comparisons. Intervals are marginal and describe only this small set's sampling variability. Costs are means of the paper's causal backbone prefill estimate evaluated at each actual input length. They exclude decoding and are not hardware measurements.

After inspecting completions, we also calculated descriptive F1 and exact match after removing one standalone leading assistant role line, if present, identically for every setting. These sensitivity scores are separate from the primary comparisons. No other answer editing was applied.
