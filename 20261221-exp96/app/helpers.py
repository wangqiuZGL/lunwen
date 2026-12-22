"""Checks reused from 93."""
from pathlib import Path
import hashlib
import torch
import torch.nn.functional as F




def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<22),b''):
            h.update(b)
    return h.hexdigest()

def require(test,msg):
    if not test:
        raise ValueError(msg)

def read_weights(p):
    return torch.load(p,map_location='cpu',weights_only=True)

