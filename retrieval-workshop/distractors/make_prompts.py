import argparse
import json
import random
import re
import sys
from pathlib import Path

from transformers import AutoTokenizer

out = Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent.parent/"nanbeige-variable-tracking"))
from benchmark import VT_TEMPLATE, VT_NAME_ALPHABET, NOISE_SENTENCE

tok = AutoTokenizer.from_pretrained("ByteDance/Ouro-1.4B", revision="574fa66cb8bf5abdc979642d01cf2b79b16bfab1", trust_remote_code=True)
parser = argparse.ArgumentParser()
parser.add_argument("--extension", action="store_true", help="Generate 168 new balanced distractor prompts")
extension = parser.parse_args().extension
rng = random.Random(6481937 if extension else 918035)
items = json.loads((out.parent/"prompts.json").read_text())
if extension:
    from benchmark import ruler_vt
    target_rng = random.Random(6328501)
    items = [vars(ruler_vt(512, lambda text: len(tok.encode(text, add_special_tokens=False)), target_rng)) for _ in range(168)]
    out = out / "extension"
    out.mkdir(exist_ok=True)
positions = [0,1,2]*(len(items)//3)
rng.shuffle(positions)
for item, rank in zip(items,positions,strict=True):
    target = re.search(r"assigned the value (\d+) in the text",item["prompt"])[1]
    values = [target]
    names = [list(item["answers"])]
    seen = set(names[0])
    for _ in range(2):
        v = f"{rng.randrange(10**7):07d}"
        while v in values:
            v = f"{rng.randrange(10**7):07d}"
        values.append(v)
        chain = []
        while len(chain)<4:
            n = "".join(rng.choices(VT_NAME_ALPHABET,k=5))
            if n not in seen:
                chain.append(n)
                seen.add(n)
        names.append(chain)
    while True:
        order = list(range(3))*4
        rng.shuffle(order)
        if sorted(range(3), key=order.index)[rank]==0 and sum(a!=b for a,b in zip(order,order[1:]))>=6:
            break
    counts = [0]*3
    assignments = []
    for c in order:
        k=counts[c]
        rhs=values[c] if k==0 else "VAR "+names[c][k-1]
        assignments.append(f"VAR {names[c][k]} = {rhs}.")
        counts[c]+=1
    depths=sorted(rng.random() for _ in assignments)
    def build(n):
        sentences = (NOISE_SENTENCE.split(". ") * 30)[:n]
        sentences=[s.rstrip(".")+"." for s in sentences]
        for depth,assignment in reversed(list(zip(depths,assignments))):
            sentences.insert(int(n*depth),assignment)
        return VT_TEMPLATE.format(haystack=" ".join(sentences),value=target,n=4)
    n=100
    prompt=build(n)
    while len(tok.encode(prompt))>513:
        n-=1
        prompt=build(n)
    for extra in range(1,32):
        candidate=" ."*extra+" "+prompt
        if len(tok.encode(candidate))==514:
            break
    assert len(tok.encode(candidate))==514
    resolved={}
    for lhs, rhs in re.findall(r"VAR ([A-Z]{5}) = (VAR [A-Z]{5}|\d+)\.",candidate):
        resolved[lhs]=resolved[rhs[4:]] if rhs.startswith("VAR ") else rhs
    assert len(resolved)==12 and {k for k,v in resolved.items() if v==target}==set(item["answers"])
    item.update(prompt=candidate,meta=dict(target_value=target,distractors=names[1]+names[2],target_root_rank=rank+1))
(out/"prompts.json").write_text(json.dumps(items,indent=2))
