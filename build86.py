from pathlib import Path
import shutil
d=Path(__file__).resolve().parent
t=d.parents[1]/'tools'
prev=d.parent/'20261215-full85'
for f in ['train_auxiliary78','evaluate_auxiliary78','auxiliary_interface78','runtime_state78','target_preserving_crop78']:
 shutil.copyfile(t/(f+'.py'),d/(f+'.py'))
def get(p):return p.read_text(encoding='utf-8-sig')
def save(name,s):
 compile(s,name,'exec')
 (d/name).write_text(s,encoding='utf8')
def cut(s,a,b,r):return s[:s.index(a)]+r+s[s.index(b,s.index(a)):]
def convert(s):
 for a,b in [('unc+','unc'),('120191','120624'),('16992','16994'),('10758','10834'),('5726','5657'),('4889','5095')]:s=s.replace(a,b)
 return s
save('runtime86.py',convert(get(t/'full_s100/runtime.py')))
s=get(t/'full_s100/train.py').replace('full_s100.runtime','runtime86').replace('full-S-20261212/v1','RefCOCO-S-Edge86/v1')
s=cut(s,"    if file_sha(paths['train_annotations'])","    source=locate", """    assert file_sha(paths['init'])=='6bd34b5c94c5eb8f887756db0ac6c65e0a8ecc8d55fb08e3099e8f55838c1818'
""")
s=cut(s,"    if paths['native_patch']","    split_root=", """    pins=load(Path('pins.json'))
    assert {p.relative_to(source).as_posix():file_sha(p) for p in source.rglob('*.py')}==pins['runtime_python_sha256']
""")
s=cut(s,"    if file_sha(paths['eval_image_manifest'])","    for name,h in evaluation", "")
s=cut(s,"    p.add_argument('--review'","    if a.resume and", """    p.add_argument('--resume',type=Path);a=p.parse_args();a.spec=a.spec.resolve();a.out=a.out.resolve()
    review=dict(source_sha256={p.name:file_sha(p) for p in Path('.').glob('*.py')})
""")
s=s.replace("STOP or time.time()>=admission['compute_cutoff']","STOP").replace('if step%128==0','if step==1 or step%64==0')
s=s.replace('    protocol=dict(','''    assert runtime['initial_backbone_sha']=='b50f91649166cf70c2d4436e700b71199fe6c3474aec191726bc126cb19bd2e5'
    protocol=dict(dataset='unc',domain=DOMAIN,edge_epochs=10,''')
save('train86.py',convert(s))
for f in ['pins.json','train84.py','edge84.py','consensus82.py','readout82.py','single82.py','report85.py']:
 shutil.copyfile(prev/f,d/f)
s=get(prev/'extract85.py')
s=cut(s,"paths={","sys.path[:0]", """spec=json.loads(Path('spec.json').read_text())
paths={k:Path(v['path']) for k,v in spec['files'].items()}
for k,p in paths.items():assert sha(p)==spec['files'][k]['sha256']
""")
s=s.replace("str(root/'assets/image_data')","spec['data_root']").replace("str(root/'assets/splits')","spec['split_root']")
s=cut(s,"ck=Path(","model=create_model", """assert cfg['dataset']=='unc'
ck=Path('training/best_full.pth')
assert sha(ck)==json.loads(Path('training/selected_model_lock.json').read_text())['sha256']
""")
s=cut(s,"        assert sha('full_train_manifest","        rows=json", "")
s=s.replace("assert Path('images.ok').exists()","assert len(ds)==120624").replace('120191','120624').replace("    if split=='val':bench(ds)","")
save('extract86.py',s)
save('fast86.py',get(prev/'fast85.py').replace('extract85','extract86'))
save('fit86.py',get(prev/'fit85.py').replace('120191','120624').replace('4700','4720'))

