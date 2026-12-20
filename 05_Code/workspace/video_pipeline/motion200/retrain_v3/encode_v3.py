"""One pass of BF16 LoRA per mode. Identical task split, only completion tokens supervised."""
import os,sys,json,random,math,time,datetime
from pathlib import Path
import torch, torch.distributed as dist
from PIL import Image
from model import load,objective
from torch.nn.utils import clip_grad_norm_
rank=int(os.getenv('LOCAL_RANK','0'));world=int(os.getenv('WORLD_SIZE','1'))
device=f'cuda:{rank}'
def encode(row,proc):
    assert row["prompt"].endswith("<think>\n")
    assert row["answer"].partition("\n</think>\n\n")[0].strip() and "<tool_call>" in row["answer"].partition("\n</think>\n\n")[2]
    images=[]
    for name in row['images']:
        with Image.open(Path('pack/images')/name) as im:images.append(im.convert('RGB'))
    kwargs=dict(text=[row['prompt']],return_tensors='pt',add_special_tokens=False)
    if images:kwargs['images']=images
    enc=proc(**kwargs)
    ids=enc.input_ids
    answer=proc.tokenizer(row['answer'],add_special_tokens=False,return_tensors='pt').input_ids
    x={'input_ids':torch.cat([ids,answer],dim=1)}
    for k in ('pixel_values','image_grid_thw'):
        if k in enc:x[k]=enc[k]
    if images:
        x['mm_token_type_ids']=(x['input_ids']==248056).int()
    return {k:v.to(device) for k,v in x.items()},ids.size(1)
