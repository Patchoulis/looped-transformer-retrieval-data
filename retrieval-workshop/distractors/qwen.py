from pathlib import Path
import argparse
import json, hashlib
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument("--extension",action="store_true")
extension=parser.parse_args().extension
if extension: root=root/"extension"
prompts=json.loads((root/'prompts.json').read_text())
name='Qwen/Qwen3-1.7B-Base'
rev='ea980cb0a6c2ae4b936e82123acc929f1cec04c1'
tok=AutoTokenizer.from_pretrained(name, revision=rev, local_files_only=True, padding_side='left')
if tok.pad_token_id is None: tok.pad_token=tok.eos_token
model=AutoModelForCausalLM.from_pretrained(name,revision=rev,dtype=torch.float16,device_map={'':0},attn_implementation='sdpa',local_files_only=True).eval()
rows=[]
with torch.inference_mode():
    for start in range(0,len(prompts),4):
        group=prompts[start:start+4]
        batch=tok([p['prompt'] for p in group],padding=True,return_tensors='pt').to('cuda')
        res=model.generate(**batch,do_sample=False,max_new_tokens=32,use_cache=True,pad_token_id=tok.pad_token_id,return_dict_in_generate=True,output_logits=True)
        assert all(torch.isfinite(x).all() for x in res.logits)
        for i,p in enumerate(group):
            gen=res.sequences[i,batch.input_ids.shape[1]:].tolist()
            if tok.eos_token_id in gen: gen=gen[:gen.index(tok.eos_token_id)]
            rows.append(dict(item=start+i,prompt_sha256=hashlib.sha256(p['prompt'].encode()).hexdigest(),tokens=int(batch.attention_mask[i].sum()),answer=tok.decode(gen,skip_special_tokens=True),generated_ids=gen))
        print(len(rows),flush=True)
assert len(rows)==(168 if extension else 24)
(root/'qwen.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
