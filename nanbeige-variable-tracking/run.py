import argparse
from collections import Counter
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DynamicCache

from benchmark import ruler_vt, first_answer_line, score_substring_all

out = Path(__file__).parent
parser = argparse.ArgumentParser()
parser.add_argument("--attention-only", action="store_true")
parser.add_argument("--notebook-subset", action="store_true")
parser.add_argument("--distractors", action="store_true")
args = parser.parse_args()
if args.distractors:
    args.notebook_subset = True
attention_only = args.attention_only
checkpoint = "Nanbeige/Nanbeige4.2-3B-Base"
revision = "4a38e817c14b9f2c4b69b1e05cbda90395872f6b"
tok = AutoTokenizer.from_pretrained(checkpoint, revision=revision, use_fast=False, padding_side="left")
tok.pad_token_id = 0
rng = random.Random(638241)
items = [ruler_vt(512, lambda s: len(tok.encode(s, add_special_tokens=False)), rng) for _ in range(24)]
prompt_path = out / "prompts.json"
if args.notebook_subset:
    from benchmark import Example
    out = out.parent / "retrieval-workshop"
    if args.distractors:
        out = out/"distractors"
    items = [Example(**row) for row in json.loads((out / "prompts.json").read_text())]
elif attention_only:
    assert json.loads(prompt_path.read_text()) == [vars(item) for item in items]
else:
    prompt_path.write_text(json.dumps([vars(item) for item in items], indent=2))
model = AutoModelForCausalLM.from_pretrained(
    checkpoint, revision=revision, trust_remote_code=True, local_files_only=True,
    torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                          bnb_4bit_compute_dtype=torch.bfloat16),
).eval()

def attention_repeat(layer):
    original = layer.forward
    def forward(hidden_states, **kwargs):
        if kwargs["loop_idx"] < ffn_passes:
            return original(hidden_states, **kwargs)
        assert not layer.enable_hyper_connection and not kwargs["output_attentions"]
        attn, _, cache = layer.self_attn(
            hidden_states=layer.input_layernorm(hidden_states),
            **{k: kwargs[k] for k in ("attention_mask", "position_ids", "past_key_value",
                                      "use_cache", "cache_position", "loop_idx")},
        )
        return hidden_states + attn, cache
    return forward

calls = Counter()
def count_call(module, inputs, output):
    calls[module] += 1

instrument = attention_only or args.notebook_subset
if instrument:
    for layer in model.model.layers:
        layer.forward = attention_repeat(layer)
        layer.self_attn.register_forward_hook(count_call)
        layer.mlp.register_forward_hook(count_call)

@torch.inference_mode()
def answers(batch, loops):
    tokens = tok([item.prompt for item in batch], padding=True, return_tensors="pt").to("cuda")
    ids, mask = tokens.input_ids, tokens.attention_mask
    cache = DynamicCache()
    generated = []
    for step in range(32):
        positions = (mask.cumsum(-1) - 1).clamp_min(0)[:, -ids.shape[1]:]
        states = model.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                             past_key_values=cache, use_cache=True)
        assert len(cache) == 22 * loops
        logits = model.lm_head(states.last_hidden_state[:, -1])
        assert torch.isfinite(logits).all()
        ids = logits.argmax(-1, keepdim=True)
        generated.append(ids)
        mask = torch.cat([mask, torch.ones_like(ids)], dim=-1)
    result = torch.cat(generated, dim=1).tolist()
    return [tok.decode(row[:row.index(2)] if 2 in row else row, skip_special_tokens=True) for row in result]

result_name = "attention-only.jsonl" if attention_only else "results.jsonl"
conditions = [(k, 1 if attention_only else k) for k in (1, 2, 3, 4)]
if args.notebook_subset:
    result_name = "nanbeige.jsonl"
    conditions = [(2, 2), (3, 3), (3, 2), (2, 1), (3, 1)]
with (out / result_name).open("w", encoding="utf8") as f:
    for loops, ffn_passes in conditions:
        model.config.num_loops = loops
        assert model.model._get_num_loops() == loops
        for offset in range(0, len(items), 4):
            batch = items[offset:offset + 4]
            calls.clear()
            for i, (item, answer) in enumerate(zip(batch, answers(batch, loops), strict=True)):
                score = score_substring_all(first_answer_line(answer), item.answers)
                print(json.dumps(dict(item=offset+i, loops=loops, ffn=ffn_passes, answer=answer, score=score)), file=f)
            if instrument:
                for layer in model.model.layers:
                    assert calls[layer.self_attn] == 32 * loops
                    assert calls[layer.mlp] == 32 * ffn_passes
            f.flush()
            print(loops, offset + len(batch), flush=True)
