import random, logging
from pathlib import Path
from typing import Any
import numpy as np
import torch

def setup_logging():
    logging.basicConfig(level=logging.INFO,format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    return logging.getLogger("mathmodel")

def seed_everything(seed:int=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def ensure_dir(path): Path(path).mkdir(parents=True,exist_ok=True)

def extract_boxed(text:str)->str|None:
    """Extract the last balanced \\boxed{...}; supports nested braces."""
    if not isinstance(text,str): return None
    hits=[]; token=r"\boxed{"; pos=0
    while True:
        start=text.find(token,pos)
        if start<0: break
        i=start+len(token); depth=1; out=[]
        while i<len(text) and depth:
            ch=text[i]
            if ch=="{":
                depth+=1
                if depth>1: out.append(ch)
            elif ch=="}":
                depth-=1
                if depth>0: out.append(ch)
            else: out.append(ch)
            i+=1
        if depth==0: hits.append("".join(out).strip())
        pos=i
    return hits[-1] if hits else None

def normalize_text(value:Any)->str:
    if value is None or (isinstance(value,float) and np.isnan(value)): return ""
    return str(value).strip()

def pick_columns(df):
    cols={str(c).lower():c for c in df.columns}
    p=next((cols[x] for x in ["problem","prompt","question","statement","task"] if x in cols),None)
    s=next((cols[x] for x in ["solution","completion","answer","proof","response"] if x in cols),None)
    if p is None or s is None: raise ValueError(f"Could not infer problem/solution columns. Found: {list(df.columns)}")
    return p,s

def is_finite_number(x):
    try: return bool(np.isfinite(float(x)))
    except (TypeError,ValueError): return False
