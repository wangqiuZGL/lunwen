"""Experiment 93. No implicit device, training, uploads or downloads."""
import argparse
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOGS = HERE.parents[1]


def paths(p):
    p.add_argument('--assets', type=Path, default=LOGS/'20261218-full90/app')
    p.add_argument('--indices', type=Path, default=LOGS/'20261220-exp92')
    p.add_argument('--base', type=Path, default=LOGS/'20261218-full91/completed')
    p.add_argument('--spm', type=Path, default=LOGS/'20261208-replication74/runtime/assets/beit3.spm')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='mode', required=True)
    p = commands.add_parser('check')
    paths(p)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--check-images',type=Path,default=LOGS/'20261206-author-error45/images')
    p.add_argument('--check-train',type=Path,default=LOGS/'20261217-mixed87/inputs')
    p.add_argument('--level', type=int, default=3, choices=range(4))
    p=commands.add_parser('predict')
    paths(p)
    p.add_argument('--image',type=Path,required=True)
    p.add_argument('--text',required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p=commands.add_parser('compare')
    paths(p)
    for name in ('left','right','out'):
        p.add_argument('--'+name,required=True,type=Path)
    for mode in ('scan','fit'):
        p=commands.add_parser(mode)
        paths(p)
        p.add_argument('--images',type=Path,required=True)
        p.add_argument('--out',type=Path,required=True)
        p.add_argument('--precision',choices=('fp32','bf16'),default='fp32')
        p.add_argument('--micro',type=int,choices=(4,8,16,32),default=8)
        p.add_argument('--workers',type=int,default=4)
        p.set_defaults(seed=93001)
        if mode=='fit':
            p.add_argument('--scan',required=True,type=Path)
            p.add_argument('--arm',required=True,choices=('B','F','E','C','M','S','FIX','P','V'))
            p.add_argument('--stage',required=True,choices=('pilot','full'))
            p.add_argument('--until',type=int,required=True,choices=(2,4,8))
            p.add_argument('--seed',type=int,default=93001,choices=(93001,93002,93003))
            p.add_argument('--resume',action='store_true')
    a = parser.parse_args()
    if a.mode in ('check','compare','predict'):
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        if a.out.suffix!='.json' or a.out.name in ('indices.json','train_pairs.json','pilot.json','rgb.json','instances_nogoogle.json'):
            parser.error('choose a separate JSON report file')
    if a.mode!='check':
        if a.mode=='predict':
            from infer93 import predict
            predict(a)
            return
        from engine93 import execute
        execute(a)
        return
    report = dict(experiment=93, device='cpu', optimizer_steps=0, level=a.level)
    if a.level>=1:
        import torch
        from data93 import Corpus,audit
        torch.set_num_threads(4)
        c=Corpus(a)
        report['data']=audit(c)
    if a.level>=2:
        from tests93 import test_model
        net,report['model']=test_model(a,c)
    if a.level>=3:
        from tests93 import integration
        report['integration']=integration(a,c,net)
    a.out.write_text(json.dumps(report, indent=2), encoding='utf8')
    print(report)


if __name__ == '__main__':
    main()
