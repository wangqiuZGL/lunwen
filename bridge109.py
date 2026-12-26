"""Put the official InstanceVG AQSM before the original OneRef box readout."""
from pathlib import Path
import hashlib

import torch
from torch import nn

from instancevg_aqsm.aqsm import AQSM

INSTANCEVG_SHA = '3e0a8a2e42505ec4c3c51b880ef3b0b9b5f4eb5fd8f74f3d04f324c7b3203c0b'


class OneRefAQSM(nn.Module):
    def __init__(self,box_head):
        super().__init__()
        self.img_embedding = nn.Conv2d(768,256,1,bias=False)
        self.lan_embedding = nn.Linear(768,256,bias=False)
        self.query_generation = AQSM(
            hidden_channels=256,num_queries=1,score_text_select=True,
            dist_guided_query_select_params=dict(enable=True,W_dist=.003))
        self.box_head = box_head
        self.query_readout = nn.Linear(256,768,bias=False)
        nn.init.zeros_(self.query_readout.weight)
        self.attention_gain = nn.Parameter(torch.zeros(()))

    def load_transplant(self,path):
        h = hashlib.sha256()
        with Path(path).open('rb') as f:
            for data in iter(lambda:f.read(1024*1024),b''):
                h.update(data)
        if h.hexdigest()!=INSTANCEVG_SHA:
            raise ValueError('Unexpected InstanceVG-B checkpoint checksum')
        pack = torch.load(path,map_location='cpu',weights_only=False)
        assert not pack.get('ema_state_dict')
        official = pack['state_dict']
        tail = 'query_generation.query_embed.weight'
        prefixes = [k[:-len(tail)] for k in official if k.endswith(tail)]
        if len(prefixes)!=1:
            raise ValueError(f'Expected one AQSM head, found {prefixes}')
        prefix = prefixes[0]
        total = 0
        for name in ('img_embedding','lan_embedding','query_generation'):
            local = getattr(self,name)
            stem = f'{prefix}{name}.'
            state = {k[len(stem):]:v for k,v in official.items() if k.startswith(stem)}
            local.load_state_dict(state,strict=True)
            total += sum(v.numel() for v in state.values())
        return dict(prefix=prefix,parameters=total)

    def forward(self, raw_visual, raw_language, text_padding, valid, projected_visual, prior, grid):
        batch = len(raw_visual)
        height,width = grid
        if raw_visual.shape!=(batch,height*width,768) or valid.shape!=(batch,height*width):
            raise ValueError('Visual tokens and valid patch mask must match OneRef grid')
        image_map = self.img_embedding(raw_visual.transpose(1,2).reshape(batch,768,height,width))
        words = self.lan_embedding(raw_language)
        query,point,attention,_ = self.query_generation(
            words,text_padding.long(),image_map,image_padding=(~valid).reshape(batch,height,width))
        attention = attention.flatten(1)
        log_response = attention.clamp_min(1e-6).log()
        center = (log_response*valid).sum(1,keepdim=True)/valid.sum(1,keepdim=True)
        residual = (log_response-center).masked_fill(~valid,0)
        combined = prior + self.attention_gain.tanh()*residual
        features = (projected_visual*combined.softmax(1)[...,None]).sum(1)
        box = self.box_head(features+self.query_readout(query[:,0])).sigmoid()
        return dict(box=box,attention=attention,point=point[:,0],response=combined)
