"""VRU refinement and matched evaluation on frozen v10f splits."""
from pathlib import Path
import torch
from .student_v10 import train, margin_loss, LABELS
from .stream_model import replay
from .trainval import evaluate

ROOT = Path('work/lab-next14')
BASE = Path('work/lab-next13/v10f')


def overlap_loss(z,base,y):
    ids = list(LABELS)
    best = base.topk(2).values.float()
    other = torch.where(base[...,ids]==best[...,:1],best[...,1:],best[...,:1])
    probs = ((z[...,ids].float()-other)*2).sigmoid()
    truth = y[...,None]==y.new_tensor(ids)
    valid = (y!=255)[...,None]
    def count(x):
        return x.flatten(0,-2).sum(0)
    tp = count(probs*truth)
    fp = count(probs*(~truth & valid))
    fn = count((1-probs)*truth)
    return margin_loss(z,base,y)+1.5*(1-(tp+1)/(tp+.45*fp+.55*fn+1)).mean()


def blend(folder, fraction, offsets):
    """Weight interpolation to constrain drift, followed by per-class log priors."""
    state = torch.load(ROOT/'v11b/model.pt',map_location='cpu',weights_only=True)
    original = torch.load(BASE/'model.pt',map_location='cpu',weights_only=True)
    for key,tensor in state['state'].items():
        if key.startswith('refiner.') and tensor.is_floating_point():
            tensor.copy_(torch.lerp(original['state'][key],tensor,fraction))
    for label,bias in offsets.items():
        state['state']['head.2.bias'].view(16,17)[:,label] += bias
    folder.mkdir(parents=True,exist_ok=True)
    torch.save(dict(state,blend=fraction,offsets=offsets),folder/'model.pt')


def benchmark(folder):
    ck = folder/'model.pt'
    replay(ck,folder,paced=True,forecast=True,free_bias=.6,capture=True,robust=True,
           consensus=True,dynamic_bias=.35,mirror=True,history=2,fused=True)
    evaluate(Path('data/trainval-eval'),BASE/'model.pt',ck,Path('data/downloads/val.zip'),
             folder/'part01.json',True,BASE/'part01.json')


if __name__=='__main__':
    import sys
    if sys.argv[1]=='train':
        train(BASE/'model.pt',ROOT,overlap_loss)
    else:
        for name in sys.argv[1:]:
            if name=='v11c':
                blend(ROOT/name,.25,{2:.22,6:.12,7:.055,8:.45,10:.15,12:.28})
            if name=='v11d':
                blend(ROOT/name,.12,{2:.14,6:.08,7:.035,8:.30,10:.10,12:.18})
            if name=='v11e':
                blend(ROOT/name,.12,{2:.25,6:.24,7:.035,8:.55,10:.10,12:.35})
            benchmark(ROOT/name)
