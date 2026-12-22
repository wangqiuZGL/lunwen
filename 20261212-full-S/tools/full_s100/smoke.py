"""Discarded full-data runtime smoke; never starts formal training."""
import argparse
import gc
import json
import sys
import time
import resource
from pathlib import Path
import torch
from runtime_state78 import atomic_json,atomic_checkpoint,file_sha,rng_snapshot,restore_rng
from full_s100.train import open_runtime,optimizer,loader,loss_on

def main():
    p=argparse.ArgumentParser()
    for k in ['spec','out']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();a.out.mkdir(exist_ok=False);torch.set_num_threads(4)
    if torch.cuda.device_count()!=1 or torch.cuda.get_device_properties(0).total_memory<40*1024**3:raise ValueError('Actual single >=40GiB GPU required')
    runtime=open_runtime(a.spec.resolve());model=runtime['model'];measurements={};work=[]
    for stage in ['warm','full']:
        opt=optimizer(runtime,stage,0);model.train();batches,_=loader(runtime,stage,0)
        micro=64 if stage=='warm' else 32;global_batch=512 if stage=='warm' else 192;acc=global_batch//micro
        torch.cuda.reset_peak_memory_stats();queries=updates=0;started=time.monotonic();opt.zero_grad(set_to_none=True)
        scalar_evidence={}
        for step,batch in enumerate(batches,1):
            loss=loss_on(runtime,batch,step);(loss/acc).backward();queries+=len(batch[2])
            if step%acc==0:
                if stage=='full' and updates==0:
                    for name,param in model.auxiliary78.named_parameters():
                        if param.grad is None or not torch.isfinite(param.grad).all() or float(param.grad)==0:raise ValueError('Missing finite nonzero scalar gradient '+name)
                        scalar_evidence[name]=dict(before=float(param),gradient=float(param.grad))
                opt.step();opt.zero_grad(set_to_none=True);updates+=1;model.auxiliary78.validate_scalars()
                if stage=='full' and updates==1:
                    for name,param in model.auxiliary78.named_parameters():
                        scalar_evidence[name]['after']=float(param)
                        if float(param)==scalar_evidence[name]['before']:raise ValueError('Scalar did not update '+name)
                if updates==4:break
        torch.cuda.synchronize();elapsed=time.monotonic()-started
        if updates!=4:raise ValueError('Incomplete smoke')
        if stage=='full' and (model.auxiliary78.log_scale.grad is not None):raise ValueError('Unexpected leftover gradient')
        measurements[stage]=dict(queries=queries,discarded_optimizer_updates=updates,seconds=elapsed,queries_per_second=queries/elapsed,
            peak_memory_bytes=torch.cuda.max_memory_allocated(),scale=float(model.auxiliary78.positive_scale()),bias=float(model.auxiliary78.bias))
        if stage=='full':measurements[stage]['scalar_gradient_and_update_evidence']=scalar_evidence
        if stage=='full':
            if not any(float(x)!=0 for x in model.auxiliary78.parameters()):raise ValueError('Calibration scalars did not update')
            # Real save/reload then replay the identical optimizer window/RNG.
            window=[];iterator=iter(batches)
            for _ in range(acc):window.append(next(iterator))
            saved_rng=rng_snapshot();checkpoint=a.out/'DISCARDED_smoke_checkpoint.pth';started_io=time.monotonic()
            atomic_checkpoint(checkpoint,dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=saved_rng))
            save_seconds=time.monotonic()-started_io
            def update():
                opt.zero_grad(set_to_none=True)
                for j,b in enumerate(window,1):(loss_on(runtime,b,j)/acc).backward()
                opt.step();opt.zero_grad(set_to_none=True);torch.cuda.synchronize()
            restore_rng(saved_rng);update();reference={n:p.detach().cpu().clone() for n,p in model.named_parameters()}
            started_io=time.monotonic();saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
            model.load_state_dict(saved['model'],strict=True);opt.load_state_dict(saved['optimizer']);restore_rng(saved['rng']);del saved
            load_seconds=time.monotonic()-started_io;update();max_error=0.
            for name,value in model.named_parameters():
                current=value.detach().cpu();expected=reference[name];max_error=max(max_error,float((current-expected).abs().max()))
                if not torch.allclose(current,expected,atol=1e-6,rtol=1e-5):raise ValueError('Real checkpoint replay differs '+name)
            measurements['checkpoint']=dict(save_seconds=save_seconds,load_seconds=load_seconds,resume_identical_window_max_error=max_error,
                extra_discarded_updates=2,bytes=checkpoint.stat().st_size,sha256=file_sha(checkpoint))
            del reference,window
        del opt,batches;gc.collect();torch.cuda.empty_cache()
    from datasets import build_dataset
    from evaluate_auxiliary78 import raw_native_target
    ds=build_dataset('val',runtime['args']);batch=runtime['collate_fn']([ds[i] for i in range(32)])
    expected=torch.stack([raw_native_target(ds.images[i]) for i in range(32)])
    if float((batch[2]-expected).abs().max())>1e-6:raise ValueError('Native validation GT mismatch')
    image,text=batch[:2];image=image.to('cuda');model.eval();started=time.monotonic()
    with torch.no_grad():pred=model(image.tensors,image.mask,text)[0]
    torch.cuda.synchronize()
    if not torch.isfinite(pred).all():raise ValueError('Nonfinite real validation forward')
    measurements['validation']=dict(queries=32,seconds=time.monotonic()-started,metrics_not_used_for_selection=True)
    atomic_json(a.out/'smoke.json',dict(status='actual_full_s100_smoke_passed',GPU=torch.cuda.get_device_name(0),
        GPU_total_memory=torch.cuda.get_device_properties(0).total_memory,measurements=measurements,all_weights_discarded=True,
        parent_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        terminated_child_max_RSS_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024,
        formal_training_updates=0,extra_discarded_physical_updates=10,spec_sha256=file_sha(a.spec)))

if __name__=='__main__':main()
