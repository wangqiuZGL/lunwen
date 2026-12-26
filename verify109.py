"""CPU smoke for native box parity, padding exclusion and training gradients."""
import argparse
from pathlib import Path

import torch
from torch import nn

from bridge109 import OneRefAQSM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--instancevg',type=Path)
    args = parser.parse_args()
    torch.manual_seed(10901)
    torch.set_num_threads(2)
    model = OneRefAQSM(nn.Sequential(nn.Linear(768,256),nn.GELU(),nn.Linear(256,4)))
    if args.instancevg is not None:
        print('OFFICIAL_TRANSPLANT',model.load_transplant(args.instancevg),flush=True)
    raw = torch.randn(2,24*24,768)
    words = torch.randn(2,64,768)
    padding = torch.arange(64)[None,:]>=torch.tensor([[13],[27]])
    valid = torch.zeros((2,24,24),dtype=torch.bool)
    valid[0,5:22,2:19] = True
    valid[1,2:23,4:18] = True
    projected = torch.randn_like(raw)
    prior = torch.randn(2,24*24)*.05
    inputs = (raw,words,padding,valid.flatten(1),projected,prior,(24,24))
    model.eval()
    result = model(*inputs)
    native = model.box_head((projected*prior.softmax(1)[...,None]).sum(1)).sigmoid()
    torch.testing.assert_close(result['box'],native,rtol=0,atol=0)
    xy = (result['point']*24).long()
    assert valid[torch.arange(len(xy)),xy[:,1],xy[:,0]].all()
    assert (result['attention'][~valid.flatten(1)]==0).all()
    torch.testing.assert_close(result['attention'].sum(1),torch.ones(2))
    image_map = model.img_embedding(raw.transpose(1,2).reshape(2,768,24,24))
    words_hidden = model.lan_embedding(words)
    old = model.query_generation(words_hidden,padding.long(),image_map)
    new = model.query_generation(words_hidden,padding.long(),image_map,image_padding=torch.zeros_like(valid))
    for upstream,integrated in zip(old,new):
        torch.testing.assert_close(upstream,integrated,atol=0,rtol=0)
    opt = torch.optim.AdamW(model.parameters(),lr=.001)
    model.train()
    for _ in range(2):
        res = model(*inputs)
        loss = (res['box']-torch.tensor([[.3,.4,.4,.2],[.1,.7,.2,.3]])).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    for module in (model.query_generation,model.img_embedding,model.lan_embedding):
        assert any(p.grad is not None and p.grad.abs().max()>0 for p in module.parameters())
    print('CPU_SMOKE_OK',result['box'].shape,'native parity, upstream parity, valid points, gradients',flush=True)


if __name__=='__main__':
    main()
