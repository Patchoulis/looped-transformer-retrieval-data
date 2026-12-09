"""Evaluate complete in-range LongBench HotpotQA prompts with greedy decoding."""
import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from urllib.request import urlopen

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DATA = "https://huggingface.co/datasets/zai-org/LongBench/resolve/5e628be450b7e67fb7ae6e201bd6d8f7056f7672/data.zip"
CONFIG = "https://raw.githubusercontent.com/THUDM/LongBench/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/config"
MODELS = {
    "Qwen": ("Qwen/Qwen3-1.7B-Base", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"),
    "Ouro": ("ByteDance/Ouro-1.4B", "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"),
}
out = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("archive", type=Path, help="LongBench data.zip (downloaded if missing)")
parser.add_argument("--reserve-cache", action="store_true",
                    help="Reserve room for all generated tokens in the Ouro KV cache to reduce memory churn.")
args = parser.parse_args()
if not args.archive.exists():
    args.archive.write_bytes(urlopen(DATA).read())
with args.archive.open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64"
with zipfile.ZipFile(args.archive) as archive:
    rows = [json.loads(s) for s in archive.read("data/hotpotqa.jsonl").splitlines()]
template = json.load(urlopen(CONFIG + "/dataset2prompt.json"))["hotpotqa"]
limit = json.load(urlopen(CONFIG + "/dataset2maxlen.json"))["hotpotqa"]
encoders = {k: AutoTokenizer.from_pretrained(repo, revision=rev, trust_remote_code=True)
            for k, (repo, rev) in MODELS.items()}
selected = []
for row in rows:
    prompt = template.format(**row)
    lengths = {k: len(t.encode(prompt, add_special_tokens=False)) for k,t in encoders.items()}
    if min(lengths.values()) >= 512 and max(lengths.values()) <= 5792:
        selected.append((row,prompt,lengths))
assert len(rows) == 200 and len(selected) == 13
output = out / "predictions.jsonl"
done = {(r["model"], r["passes"], r["id"]) for r in
        (json.loads(s) for s in output.read_text().splitlines())} if output.exists() else set()
verify = {}
if args.reserve_cache and output.exists():
    for line in output.read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        if r["model"]=="Ouro" and r["passes"]==4 and r["input_tokens"]>4096:
            verify[(r["model"],4,r["id"])] = r["generated_ids"]
            break
for name,(repo,rev) in MODELS.items():
    depths = [1] if name == "Qwen" else [1,4,3,5]
    if all((name,d,r["_id"]) in done for d in depths for r,_,_ in selected):
        continue
    tok = encoders[name]
    model = AutoModelForCausalLM.from_pretrained(repo, revision=rev, trust_remote_code=True,
            torch_dtype=torch.float16, device_map={"":0}, attn_implementation="sdpa").eval()
    if name == "Ouro":
        Cache = sys.modules[type(model).__module__].UniversalTransformerCache
        class ReservedCache(Cache):
            def __init__(self, layers, capacity):
                super().__init__(layers)
                self.capacity = capacity
                self.buffers = {}

            def update(self,key_states,value_states,layer_idx,cache_kwargs=None):
                if layer_idx not in self.buffers:
                    shape = list(key_states.shape)
                    shape[2] = self.capacity
                    self.buffers[layer_idx] = (key_states.new_empty(shape),value_states.new_empty(shape))
                    self.key_cache.append(None)
                    self.value_cache.append(None)
                start = self.get_seq_length(layer_idx)
                end = start + key_states.shape[2]
                k,v = self.buffers[layer_idx]
                k[:,:,start:end,:].copy_(key_states)
                v[:,:,start:end,:].copy_(value_states)
                self.key_cache[layer_idx],self.value_cache[layer_idx] = k[:,:,:end,:],v[:,:,:end,:]
                self._seen_tokens = end
                return self.key_cache[layer_idx],self.value_cache[layer_idx]
    for d in depths:
        for row,prompt,lengths in selected:
            key = (name,d,row["_id"])
            if key in done and key not in verify:
                continue
            ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
            kw = {}
            cache = None
            if name == "Ouro":
                model.config.total_ut_steps = model.model.total_ut_steps = d
                layers = len(model.model.layers)*d
                cache = ReservedCache(layers, ids.shape[1]+limit) if args.reserve_cache else Cache(layers)
                kw["exit_at_step"] = d-1
            tokens = []
            with torch.inference_mode():
                for _ in range(limit):
                    result = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1, **kw)
                    cache = result.past_key_values
                    logits = result.logits[:, -1, :]
                    assert torch.isfinite(logits).all()
                    ids = logits.argmax(-1, keepdim=True)
                    tokens.append(ids.item())
                    del result, logits
                    if tokens[-1] == tok.eos_token_id:
                        break
            del cache
            if key in verify:
                assert verify.pop(key) == tokens, "Cache implementations yielded different generations"
                print("Checked cached generation",row["_id"],flush=True)
                continue
            record = dict(id=row["_id"], model=name, passes=d, input_tokens=lengths[name],
                          answer=tok.decode(tokens, skip_special_tokens=True), gold=row["answers"],
                          generated_ids=tokens, reserved_cache=bool(name=="Ouro" and args.reserve_cache))
            with output.open("a",encoding="utf8") as f:
                f.write(json.dumps(record)+"\n")
            print(name,d,row["_id"],flush=True)
    del model
    torch.cuda.empty_cache()
