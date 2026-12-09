"""Paired attention sweep on the first 24 items of the stable-seed notebook cell."""
import ast
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
import zlib

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parent / "nanbeige-variable-tracking"))
from benchmark import ruler_vt, first_answer_line, score_substring_all
parser = argparse.ArgumentParser()
parser.add_argument("--distractors", action="store_true")
parser.add_argument("--extension", action="store_true")
args = parser.parse_args()
distractors = args.distractors or args.extension
if distractors:
    out = out/"distractors"
    if args.extension:
        out = out/"extension"

repo = "ByteDance/Ouro-1.4B"
rev = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
tok = AutoTokenizer.from_pretrained(repo, revision=rev, trust_remote_code=True)
count = lambda s: len(tok.encode(s, add_special_tokens=False))
if (out / 'prompts.json').exists():
    from benchmark import Example
    items = [Example(**r) for r in json.loads((out / 'prompts.json').read_text())]
else:
    notebook = json.loads((Path.home() / "Downloads/looped_transformers_long_context.ipynb").read_text(encoding="utf8"))
    helpers = {"LENGTH_FILLER": " .", "EQUALIZE_MAX_SPREAD": .10, "EQUALIZE_MAX_TRIES": 4}
    for cell in notebook["cells"]:
        src = "".join(cell["source"])
        if "def _pad_prompt_to_length" in src:
            for node in ast.parse(src).body:
                if getattr(node, "name", None) in ("_pad_prompt_to_length", "equalize_lengths"):
                    exec(ast.unparse(node), helpers)
    rng = random.Random(1234 + zlib.crc32(b"ruler_vt|512") % 10000)
    items = [ruler_vt(512, count, rng) for _ in range(100)]
    texts = helpers["equalize_lengths"]([i.prompt for i in items], count)
    items = items[:24]
    for item, prompt in zip(items, texts):
        item.prompt = prompt
    (out/"prompts.json").write_text(json.dumps([vars(i) for i in items], indent=2))
model = AutoModelForCausalLM.from_pretrained(repo, revision=rev, trust_remote_code=True,
    torch_dtype=torch.float16, device_map={"": 0}, attn_implementation="sdpa").eval()
cache_class = sys.modules[type(model).__module__].UniversalTransformerCache
calls = Counter()
def counted(module, inputs, outputs):
    calls[module] += 1

def patched(layer):
    original = layer.forward
    def forward(hidden_states, **kwargs):
        ut = kwargs["current_ut"]
        do_attn, do_ffn = ut < depth, ut < ffn
        if do_attn and do_ffn:
            return original(hidden_states, **kwargs)
        if do_attn:
            attn, _ = layer.self_attn(hidden_states=layer.input_layernorm(hidden_states), **kwargs)
            return hidden_states + layer.input_layernorm_2(attn)
        assert do_ffn
        return hidden_states + layer.post_attention_layernorm_2(layer.mlp(layer.post_attention_layernorm(hidden_states)))
    return forward

layers = model.model.layers
for layer in layers:
    layer.forward = patched(layer)
    layer.mlp.register_forward_hook(counted)
    layer.self_attn.register_forward_hook(counted)

@torch.inference_mode()
def run_batch(batch, depth):
    rounds = max(depth, ffn)
    model.config.total_ut_steps = model.model.total_ut_steps = rounds
    ids = tok([i.prompt for i in batch], return_tensors="pt").input_ids.to("cuda")
    cache = cache_class(len(layers)*rounds)
    calls.clear()
    generated = []
    for _ in range(32):
        logits = model(input_ids=ids, past_key_values=cache, use_cache=True,
                       exit_at_step=rounds-1, logits_to_keep=1).logits[:, -1, :]
        assert torch.isfinite(logits).all()
        ids = logits.argmax(-1, keepdim=True)
        generated.append(ids)
    assert all(calls[l.self_attn] == 32*depth and calls[l.mlp] == 32*ffn for l in layers)
    answers = []
    for seq in torch.cat(generated, dim=1).tolist():
        if tok.eos_token_id in seq:
            seq = seq[:seq.index(tok.eos_token_id)]
        answers.append(tok.decode(seq, skip_special_tokens=True))
    return answers

with (out/"ouro.jsonl").open("w", encoding="utf8") as f:
    schedules = [(k,4) for k in range(1,9)]
    if distractors:
        schedules.extend((k,k) for k in (1,2,3,5,6,8))
    if args.extension:
        schedules = [(1,1),(4,4)]
    for depth, ffn in schedules:
        buckets = {}
        for i, item in enumerate(items):
            buckets.setdefault(count(item.prompt), []).append(i)
        for indices in buckets.values():
            batch_size = 2 if distractors and depth >= 6 else 4
            for offset in range(0, len(indices), batch_size):
                group = indices[offset:offset+batch_size]
                for i, answer in zip(group, run_batch([items[j] for j in group], depth), strict=True):
                    print(json.dumps(dict(item=i, loops=depth, ffn=ffn, answer=answer,
                        score=score_substring_all(first_answer_line(answer), items[i].answers))), file=f)
                f.flush()
        print("Finished attention depth", depth, flush=True)
