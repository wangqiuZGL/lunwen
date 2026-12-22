"""Apply frozen B and C on the reserved half. No fitting, no test access."""
from decode94 import *
torch.set_num_threads(3)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
par=parameters()
models={}
for arm in ('B','C'):
    model=Head(arm=='C')
    state=read_weights(HERE/(arm+'94001.pt'))
    assert state['epochs']==2 and state['arm']==arm
    model.load_state_dict(state['weights'])
    models[arm]=model.eval().cuda()
evaluate(models,par,1)
