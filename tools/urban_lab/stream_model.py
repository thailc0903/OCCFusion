"""Train a small height-channel BEV network and benchmark raw-frame CUDA replay."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter, sleep

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tools import evaluate_occupancy as occ
from .stream_features import DATA, GT, frames, rasterize, read_packet, sensors


def block(i, o, stride=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, stride, 1, bias=False), nn.BatchNorm2d(o), nn.SiLU())


class StreamNet(nn.Module):
    """One current sensor frame in, semantic logits at 16 heights out."""
    def __init__(self, spatial=False, lidar_gate=False):
        super().__init__()
        self.lidar_gate = lidar_gate
        self.local = nn.Sequential(block(24,32),block(32,32))
        self.mid = nn.Sequential(block(32,48,2),block(48,48))
        self.context = nn.Sequential(block(48,64,2),block(64,64),block(64,64),nn.Conv2d(64,48,1))
        self.decode = nn.Sequential(block(48,48),nn.Conv2d(48,32,1))
        self.head = nn.Sequential(block(32,48),block(48,48),nn.Conv2d(48,16*17,1))
        self.correction = None
        self.refiner = None
        self.register_buffer('compact_bias',None)
        self.register_buffer('return_bias',None)
        if spatial:
            self.add_spatial_head()

    def add_spatial_head(self):
        if self.correction is not None:
            raise ValueError('Spatial head already initialized')
        # Predict a bounded correction at each height from a 3x3 BEV neighborhood.
        self.correction = nn.Sequential(nn.Conv2d(48,16,3,padding=1),nn.SiLU(),
                                        nn.Conv2d(16,48,1),nn.Tanh())
        nn.init.zeros_(self.correction[2].weight)
        nn.init.zeros_(self.correction[2].bias)
        return self.correction.to(self.head[-1].weight,memory_format=torch.channels_last)

    def add_refiner(self):
        if self.correction is None or self.refiner is not None:
            raise ValueError('Expected a spatial parent without a refiner')
        self.refiner = nn.Sequential(block(72,24),block(24,24),nn.Conv2d(24,48,1))
        nn.init.zeros_(self.refiner[-1].weight)
        nn.init.zeros_(self.refiner[-1].bias)
        return self.refiner.to(self.head[-1].weight,memory_format=torch.channels_last)

    def load_state_dict(self, state_dict, *args, **kwargs):
        if self.compact_bias is None and 'compact_bias' in state_dict:
            self.compact_bias = self.head[-1].weight.new_empty(2,3)
        if self.return_bias is None and 'return_bias' in state_dict:
            self.return_bias = self.head[-1].weight.new_empty(3)
        if self.refiner is None and 'refiner.0.0.weight' in state_dict:
            self.add_refiner()
        return super().load_state_dict(state_dict,*args,**kwargs)

    def forward(self, x, return_base=False, fuse_updates=False):
        a = self.local(x)
        b = self.mid(a)
        c = self.decode(b + F.interpolate(self.context(b), size=b.shape[-2:]))
        h = self.head[1](self.head[0](a + F.interpolate(c, size=a.shape[-2:])))
        z = self.head[2](h).permute(0,2,3,1).unflatten(-1,(16,17))
        if self.correction is None:
            return z
        base = z.detach().clone() if return_base and self.refiner is None else None
        delta = self.correction(h).permute(0,2,3,1).unflatten(-1,(16,3))
        if not fuse_updates:
            for i,label in enumerate((2,6,7)):
                z[...,label] += delta[...,i]
        if self.lidar_gate:
            # Require local vertical evidence before boosting a pedestrian.
            # Distinguish a sparse upright cluster from a continuous wall.
            levels = x[:,8:13].sum(1,keepdim=True)
            upright = F.max_pool2d(levels,3,1,1)>=2
            coverage = F.avg_pool2d((levels>0).to(x.dtype),5,1,2)
            bonus = torch.where(upright & (coverage<.4),.20,-.08).to(x.dtype)
            if not fuse_updates:
                z[...,7] += bonus[:,0,:,:,None]
            if self.compact_bias is not None:
                # Require nearby vertical returns but discount tall structures.
                high = F.max_pool2d(x[:,13:16].amax(1,keepdim=True),3,1,1)
                compact = (upright & (coverage<.4) & (high==0))[:,0,:,:,None]
                adjustment = torch.where(compact,self.compact_bias[0],self.compact_bias[1])
                if self.return_bias is not None:
                    hit = (x[:,8:12].amax(1)>0)[...,None]
                    adjustment = adjustment + hit.to(x.dtype)*self.return_bias
                if not fuse_updates:
                    for i,label in enumerate((2,6,7)):
                        z[...,label] += adjustment[...,i,None]
        if self.refiner is not None:
            base = z.detach().clone() if return_base else None
            residual = self.refiner(torch.cat((h,x.to(h.dtype)),1)).clamp(-2,2)
            residual = residual.permute(0,2,3,1).unflatten(-1,(16,3))
            if fuse_updates:
                from .fused_labels import update_vru
                return update_vru(z,delta,bonus,adjustment,residual)
            for i,label in enumerate((2,6,7)):
                z[...,label] += residual[...,i]
        return (z,base) if return_base else z


def teacher_targets(rows, manifest):
    from tools.train_temporal_4d import VerifiedAssetLoader
    loader = VerifiedAssetLoader(None)
    indices = {r['token']: i for i,r in enumerate(rows)}
    targets = np.full((len(rows),200,200,16),255,np.uint8)
    seen = set()
    for window in json.loads(manifest.read_bytes())['windows']:
        if window['status'] != 'ready':
            continue
        for entry in window['history']:
            token = entry['sample_token']
            if token not in indices:
                raise ValueError('Teacher outside mini_train')
            if token in seen:
                continue
            labels, confidence, _ = loader.load_cached_frame(entry)
            valid = (confidence >= .75) & (labels > 0) & (labels < 17)
            targets[indices[token]][valid] = labels[valid]
            seen.add(token)
    if not seen or not np.any(targets != 255):
        raise ValueError('No usable teacher predictions')
    print('Verified teacher frames',len(seen),flush=True)
    return targets


def semantic_dice(logits, labels):
    """Macro Dice for observed foreground classes. Exclude unknown voxels."""
    logits = logits.reshape(-1,17)
    labels = labels.flatten()
    valid = labels != 255
    ids = torch.arange(17,device=logits.device)
    targets = labels[:,None] == ids
    probs = logits.float().softmax(-1) * valid[:,None]
    counts = targets.sum(0)[1:]
    dice = 2*(probs*targets).sum(0)[1:]/(counts+probs.sum(0)[1:]).clamp_min(1.)
    return ((1-dice)*(counts>0)).sum()/(counts>0).sum().clamp_min(1)


def check_training(state, groups):
    rows = state['train']
    n = len(groups['train'])
    if rows[:n] != groups['train']:
        raise ValueError('Unexpected training split')
    if len(rows)>n:
        from .rare_train import check_extra
        check_extra(rows[n:],groups)


def vulnerable_loss(logits,labels):
    """Tversky on present VRUs plus hard negatives even in pedestrian-free crops."""
    labels = labels.flatten()
    ids = torch.tensor([2,6,7],device=labels.device)
    p = logits.reshape(-1,17).float().softmax(-1).index_select(1,ids)
    valid = labels[:,None]!=255
    positive = labels[:,None]==ids
    tp = (p*positive).sum(0)
    fp = (p*(valid & ~positive)).sum(0)
    count = positive.sum(0)
    alpha = p.new_tensor([.4,.4,.65])
    score = tp/(tp+alpha*fp+(1-alpha)*(count-tp)).clamp_min(1e-6)
    pedestrian_fp = p[:,2]*(valid[:,0] & ~positive[:,2])
    hard = pedestrian_fp.topk(min(2048,len(labels))).values.square().mean()
    return ((1-score)*(count>0)).sum()/(count>0).sum().clamp_min(1)+.25*hard


def transfer_loss(student, rare, vru, labels):
    """Preserve Rare's distribution, switching to VRU only on verified positives."""
    y = labels.flatten()
    valid = y != 255
    ids = torch.tensor([2,6,7],device=y.device)
    positives = y[:,None] == ids
    target = y.clamp_max(16).unsqueeze(1)
    with torch.no_grad():
        # Use margins against all other classes, independent of logit offsets.
        def confidence(logits):
            scores = logits.reshape(-1,17).float()
            return (scores.gather(1,target).flatten()-scores.logsumexp(1))
        use_vru = positives.any(1) & (confidence(vru)>confidence(rare))
        teacher = torch.where(use_vru[:,None],vru.reshape(-1,17),rare.reshape(-1,17))
        soft = (teacher.float()/2).softmax(-1)
    logits = student.reshape(-1,17).float()
    kl = F.kl_div((logits/2).log_softmax(-1),soft,reduction='none').sum(1)*4
    distill = (kl*valid).sum()/valid.sum().clamp_min(1)
    probs = logits.softmax(-1).index_select(1,ids)
    tp = (probs*positives).sum(0)
    fp = (probs*(valid[:,None] & ~positives)).sum(0)
    count = positives.sum(0)
    alpha = probs.new_tensor([.32,.32,.37])
    overlap = tp/(tp+alpha*fp+(1-alpha)*(count-tp)).clamp_min(1e-6)
    tversky = ((1-overlap)*(count>0)).sum()/(count>0).sum().clamp_min(1)
    # Penalize false positives only on known negative voxels.
    hard = (probs*(valid[:,None] & ~positives)).topk(min(len(y),512),dim=0).values
    return .35*distill + .55*tversky + .04*hard.square().mean()


def refinement_loss(logits, anchor, labels):
    """Recover missed VRUs while ranking confusing negatives below true positives."""
    y = labels.flatten()
    valid = y != 255
    z = logits.reshape(-1,17).float()
    ids = y.new_tensor([2,6,7])
    pos = y[:,None] == ids
    neg = valid[:,None] & ~pos
    with torch.no_grad():
        target = (anchor.detach().reshape(-1,17).float()/2).softmax(-1)
    # Anchor non-VRU classes to Student, excluding uncertain/unknown labels.
    preserve = valid & ~pos.any(1)
    kl = F.kl_div((z/2).log_softmax(-1),target,reduction='none').sum(1)*4
    retain = (kl*preserve).sum()/preserve.sum().clamp_min(1)
    # Score each class against its strongest competitor, at replay calibration.
    from .stream_flow import DYNAMIC
    bias = z.new_tensor(DYNAMIC.astype('f'))*.35
    bias[0] = .6
    z = z+bias
    best, index = z.topk(2,dim=1)
    other = torch.where(index[:,:1]==ids,best[:,1:2],best[:,:1])
    margins = z.index_select(1,ids)-other
    k = min(len(y),256)
    hard = margins.masked_fill(~neg,-torch.inf).topk(k,dim=0).values
    # Detach the negative cutoff so recall cannot improve by lowering it alone.
    cutoff = hard[-1].detach().clamp(0,1)
    recall = (F.softplus(.35+cutoff-margins)*pos).sum(0)/pos.sum(0).clamp_min(1)
    precision = F.softplus(hard+.25).mean(0)
    return .45*retain + (recall*z.new_tensor([.025,.025,.045])).sum() + .055*precision.mean()


def isolate_vru_head(model):
    """Keep all backbone features, BN statistics and competing logits fixed."""
    model.eval().requires_grad_(False)
    head = model.head[-1].requires_grad_(True)
    mask = torch.zeros_like(head.bias).view(16,17)
    mask[:,[2,6,7]] = 1
    for param in head.parameters():
        param.register_hook(lambda grad: grad * mask.reshape(-1,*([1]*(grad.ndim-1))))
    return head


def selective_loss(logits, labels):
    """Optimize per-class overlap at replay biases, counting every known negative."""
    from .stream_flow import DYNAMIC
    y = labels.flatten()
    ids = y.new_tensor([2,6,7])
    z = logits.reshape(-1,17).float()
    bias = z.new_tensor(DYNAMIC.astype('f'))*.35
    bias[0] = .6
    z = z+bias
    best,index = z.detach().topk(2,dim=1)
    competing = torch.where(index[:,:1]==ids,best[:,1:2],best[:,:1])
    margin = z.index_select(1,ids)-competing
    pos = y[:,None]==ids
    neg = (y[:,None]!=255) & ~pos
    p = torch.sigmoid(margin/.35)
    tp,fp = (p*pos).sum(0),(p*neg).sum(0)
    count = pos.sum(0)
    overlap = tp/(count+fp+1)
    # Rare positives can start far below the decision boundary. Rank them
    # against hard negatives, including batches where a class is absent.
    hard = margin.masked_fill(~neg,-torch.inf).topk(min(len(y),64),dim=0).values
    penalty = F.softplus(hard+.15).mean(0)
    recover = (F.softplus(-margin)*pos).sum(0)/count.clamp_min(1)
    return (1-overlap+.025*penalty+.009*recover).mean()


def anchored_loss(logits, reference, labels, spatial=False):
    """Learn small class-specific corrections around v1's deployed decision boundary."""
    from .stream_flow import DYNAMIC
    y = labels.flatten()
    ids = y.new_tensor([2,6,7])
    bias = logits.new_tensor(DYNAMIC.astype('f'),dtype=torch.float32)*.35
    bias[0] = .6
    def margin(raw):
        scores = raw.reshape(-1,17).float()+bias
        top,idx = scores.detach().topk(2,dim=1)
        other = torch.where(idx[:,:1]==ids,top[:,1:2],top[:,:1])
        return scores.index_select(1,ids)-other
    old = margin(reference.detach())
    current = margin(logits)
    pos = y[:,None]==ids
    neg = (y[:,None]!=255) & ~pos
    # Use the same reference to select both sides; do not push down an
    # absent class on every random crop, as happened with top-k negatives.
    def avg(term,w):
        return (term*w).sum(0)/w.sum(0).clamp_min(1)
    near = torch.exp(-old.abs()/1.5)
    hit = avg(F.softplus(.25-current),pos*(.1+near))
    reject = avg(F.softplus(.25+current),neg*torch.sigmoid(old/.45))
    drift = (current-old).square()
    hold = avg(drift,pos*(1.+(old>=0).float()))+avg(drift,neg*near)
    lost = avg(F.relu(old-current).square(),pos & (old>=0))
    recall = current.new_tensor([1.,1.25,1.1])
    present = pos.any(0).float()
    if spatial:
        # Concentrate on repairable misses rather than already confident hits.
        # Match hard negatives on a similar margin scale to limit FP growth.
        missed = pos & (old<0) & (old>=-1.25)
        hard = neg & (old>=-1.) & (old<=1.)
        recover = avg(F.softplus(.2-current),missed)
        suppress = avg(F.softplus(.2+current),hard)
        balance = current.new_tensor([1.,1.15,1.1])
        return ((balance*recover*missed.any(0)+suppress*present)*.65
                +.15*hold+lost+.1*hit).mean()
    return ((recall*hit+reject)*present+.8*hold+2*lost).mean()


def pedestrian_rows(model):
    """Keep the shared v5 features and both two-wheeler scores fixed."""
    model.eval().requires_grad_(False)
    head = model.correction[2].requires_grad_(True)
    mask = (torch.arange(48,device=head.bias.device)%3==2)
    head.weight.register_hook(lambda g:g*mask[:,None,None,None])
    head.bias.register_hook(lambda g:g*mask)
    return head


def pedestrian_loss(logits,reference,labels):
    """Train at replay calibration. Separately penalize excess soft FP over v1."""
    from .stream_flow import DYNAMIC
    y = labels.flatten()
    bias = logits.new_tensor(DYNAMIC.astype('f'),dtype=torch.float32)*.35
    bias[0] = .6
    def margin(tensor):
        scores = tensor.reshape(-1,17).float()+bias
        top,idx = scores.detach().topk(2,dim=1)
        return scores[:,7]-torch.where(idx[:,0]==7,top[:,1],top[:,0])
    old = margin(reference.detach())
    now = margin(logits)
    pos = y==7
    neg = (y!=255) & ~pos
    def mean(term,mask):
        return (term*mask).sum()/mask.sum().clamp_min(1)
    # Only scores within one logit of the original boundary can change winner.
    band = old.abs()<=1.
    recover = mean(F.softplus(.25-now),pos & band)
    preserve = mean(F.relu(old-now).square(),pos & (old>=0))
    hard = neg & band
    weight = 1.+.5*((y==0)|(y==15)).float()
    reject = mean(F.softplus(.25+now),hard*weight)
    p,q = torch.sigmoid(now/.18),torch.sigmoid(old/.18)
    excess = F.relu(((p-q)*neg).sum()/(q*neg).sum().clamp_min(16))
    return 1.15*recover+reject+.8*preserve+.5*excess.square()


def train(folder, path, epochs, teacher=None, init=None, dice_weight=0., transpose=False,
          focus=False, exclude=(), vru=False, rare=None, mentor=None, refine=False, selective=False,
          anchored=False, spatial=False, pedestrian_parent=None):
    started = perf_counter()
    rows = json.loads((folder/'training.json').read_bytes())
    if rows != frames()['train'] or not rows:
        raise ValueError('Expected only the mini_train split')
    nmini = len(rows)
    if pedestrian_parent and not spatial:
        raise ValueError('Pedestrian tuning requires a spatial parent')
    if spatial and not anchored:
        raise ValueError('Spatial corrections require anchored training')
    if anchored and not selective:
        raise ValueError('Anchored training requires --selective')
    if selective and (not refine or dice_weight):
        raise ValueError('Selective tuning requires --refine without --dice-weight')
    if refine and (not rare or not init or mentor):
        raise ValueError('Refinement needs Student and its training caches')
    if mentor and not rare:
        raise ValueError('Transfer needs the Rare train cache')
    if rare:
        from .rare_train import check_extra
        if exclude or teacher or vru or focus or not init:
            raise ValueError('Use rare fine-tuning with a mini checkpoint only')
        for source in (folder,rare):
            if json.loads((source/'history.json').read_bytes())!=2:
                raise ValueError('Both caches require history 2')
        extra = json.loads((rare/'training.json').read_bytes())
        check_extra(extra,frames())
        rows.extend(extra)
    if exclude:
        if teacher or init or not set(exclude) < {r['scene'] for r in rows}:
            raise ValueError('Holdout needs disjoint scenes and fresh weights')
        rows = [r for r in rows if r['scene'] not in exclude]
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    xs = np.empty((len(rows),24,200,200),dtype='float16')
    ys = np.empty((len(rows),200,200,16),dtype='uint8')
    for i,row in enumerate(rows):
        source = folder if i<nmini else rare
        with np.load(source/(row['token']+'.npz'),allow_pickle=False) as f:
            xs[i],ys[i] = f['x'],f['y']
    model = StreamNet().cuda().to(memory_format=torch.channels_last)
    if rare:
        anchors = {label:{} for label in (2,6,7)}
        for i,y in enumerate(ys):
            for label,by_frame in anchors.items():
                xy = np.argwhere((y==label).any(-1))
                if len(xy):
                    by_frame[i] = xy
        pools = {k:np.array(list(v)) for k,v in anchors.items() if v}
        print('VRU train frames', {k:len(v) for k,v in pools.items()},flush=True)
    if focus:
        centers = [np.argwhere(((y>0)&(y<=10)).any(-1)) for y in ys]
    if vru:
        # Select a present class first, so a large pedestrian cluster cannot
        # drown out a bicycle. These are training labels only.
        targets_xy = [[xy for label in (2,6,7)
                       if len(xy := np.argwhere((y==label).any(-1)))] for y in ys]
    if init:
        base = torch.load(init,map_location='cpu',weights_only=True)
        if base['train'] != (rows if mentor or refine else rows[:nmini]):
            raise ValueError('Unexpected training split')
        model.load_state_dict(base['state'])
    if refine:
        if not base.get('mentor_sha256') or base.get('rare_train_count')!=len(extra):
            raise ValueError('Expected a distilled Student checkpoint')
        if spatial:
            model.eval().requires_grad_(False)
            head = model.add_spatial_head()
            if pedestrian_parent:
                parent = torch.load(pedestrian_parent,map_location='cpu',weights_only=True)
                if (not parent.get('spatial') or parent.get('pedestrian_parent') or parent['train']!=rows
                        or parent.get('init_sha256')!=hashlib.sha256(init.read_bytes()).hexdigest()
                        or any(not torch.equal(parent['state'][k],v) for k,v in base['state'].items())):
                    raise ValueError('Expected v5 spatial checkpoint on the same frozen backbone')
                model.load_state_dict(parent['state'])
                head = pedestrian_rows(model)
        elif selective:
            head = isolate_vru_head(model)
        if not selective or (anchored and not spatial):
            anchor = StreamNet()
            anchor.load_state_dict(base['state'])
            anchor.eval().requires_grad_(False).cuda().to(memory_format=torch.channels_last)
        if set(pools)!={2,6,7}:
            raise ValueError('Missing a VRU class in training features')
    if mentor:
        guide = torch.load(mentor,map_location='cpu',weights_only=True)
        mentor_hash = hashlib.sha256(mentor.read_bytes()).hexdigest()
        if (guide['train']!=rows[:nmini] or not guide.get('vru')
                or base.get('init_sha256')!=mentor_hash or base.get('rare_train_count')!=len(extra)):
            raise ValueError('Expected the matching VRU parent and Rare child')
        def frozen(state):
            net = StreamNet()
            net.load_state_dict(state['state'])
            return net.eval().requires_grad_(False).cuda().to(memory_format=torch.channels_last)
        rare_net, vru_net = frozen(base), frozen(guide)
    hints = teacher_targets(rows, teacher) if teacher else None
    learning_rate = .0002 if mentor else .0004 if rare else .001 if init else .003
    if refine:
        learning_rate = .00012
    # Decoupled weight decay would silently move even zero-gradient rows.
    optimizer = (torch.optim.Adam(head.parameters(),lr=.0005 if spatial else .00018 if anchored else .00045) if selective else
                 torch.optim.AdamW(model.parameters(), lr=learning_rate))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.00004 if mentor or refine else .00015)
    scaler = torch.cuda.amp.GradScaler()
    # Reduce the dominance of empty voxels, keep rare traffic classes supervised.
    weight = torch.tensor([.18,3,5,3,2,4,5,5,4,4,3,1,2,2,2,1,1],device='cuda')
    if vru:
        weight[[2,6,7]] *= 1.4
    if rare:
        weight[[2,6]] *= 1.4
    if mentor or refine:
        weight[7] *= 1.45
    history = []
    for epoch in range(epochs):
        order = rng.permutation(len(rows))
        losses = []
        batch = 4 if mentor or refine else 8
        for begin in range(0, len(rows), batch):
            crops, targets, auxiliary = [], [], []
            for i in order[begin:begin+batch]:
                x0,y0 = rng.integers(0,113,2)
                # Alternate two different targeted crops with two ordinary crops.
                targeted = rare and pools and (len(crops)<2 if refine else rng.random()<(.45 if mentor else .3))
                if targeted:
                    label = (2,6,7)[(epoch+begin//batch+len(crops))%3] if refine else rng.choice(list(pools))
                    if pedestrian_parent:
                        label = 7
                    i = rng.choice(pools[label])
                    xy = anchors[label][i]
                    x0,y0 = np.clip(xy[rng.integers(len(xy))]-rng.integers(12,76,2),0,112)
                if vru and targets_xy[i] and rng.random()<.35:
                    choices = targets_xy[i]
                    points = choices[rng.integers(len(choices))]
                    x0,y0 = np.clip(points[rng.integers(len(points))]-rng.integers(12,76,2),0,112)
                if focus and len(centers[i]) and rng.random()<.4:
                    center = centers[i][rng.integers(len(centers[i]))]
                    x0,y0 = np.clip(center-rng.integers(16,72,2),0,112)
                x = xs[i,:,x0:x0+88,y0:y0+88].copy()
                y = ys[i,x0:x0+88,y0:y0+88]
                if teacher:
                    hint = hints[i,x0:x0+88,y0:y0+88]
                if rng.random() < .5:
                    x, y = x[:,::-1],y[::-1]
                    x[19] *= -1
                    if teacher:
                        hint = hint[::-1]
                if (teacher or focus or exclude or vru or rare) and rng.random() < .5:
                    x,y = x[:,:,::-1],y[:,::-1]
                    if teacher:
                        hint = hint[:,::-1]
                    x[20] *= -1
                if transpose and rng.random() < .5:
                    x,y = x.swapaxes(1,2),y.swapaxes(0,1)
                    x[[19,20]] = x[[20,19]]
                    if teacher:
                        hint = hint.swapaxes(0,1)
                if teacher:
                    auxiliary.append(hint)
                if rng.random() < .15:
                    x[18:21] = x[23] = 0
                if rng.random() < .10:
                    x[21:23] = 0
                crops.append(x)
                targets.append(y)
            xx = torch.from_numpy(np.stack(crops)).cuda().to(memory_format=torch.channels_last)
            yy = torch.from_numpy(np.stack(targets)).cuda().long()
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                if spatial:
                    logits,reference = model(xx,return_base=True)
                else:
                    logits = model(xx)
                if pedestrian_parent:
                    loss = pedestrian_loss(logits,reference,yy)
                elif anchored:
                    if not spatial:
                        with torch.no_grad():
                            reference = anchor(xx)
                    loss = anchored_loss(logits,reference,yy,spatial=spatial)
                elif selective:
                    loss = selective_loss(logits,yy)
                else:
                    loss = F.cross_entropy(logits.reshape(-1,17), yy.flatten(), weight, ignore_index=255)
                if dice_weight:
                    loss = loss + dice_weight * semantic_dice(logits,yy)
                if refine and not selective:
                    with torch.no_grad():
                        anchor_logits = anchor(xx)
                    loss = loss + refinement_loss(logits,anchor_logits,yy)
                elif mentor:
                    with torch.no_grad():
                        rare_logits, vru_logits = rare_net(xx), vru_net(xx)
                    loss = loss + transfer_loss(logits,rare_logits,vru_logits,yy)
                elif rare and not selective:
                    loss = loss + .45*vulnerable_loss(logits,yy)
                if teacher:
                    hh = torch.from_numpy(np.stack(auxiliary)).cuda().long().flatten()
                    mask = (hh != 255) & ((yy.flatten() == hh) | (yy.flatten() == 255))
                    selected = logits.reshape(-1,17)[mask]
                    loss = loss + .35 * F.cross_entropy(selected,hh[mask],reduction='sum') / max(1,len(selected))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.detach())
        schedule.step()
        history.append(float(torch.stack(losses).mean()))
        if not np.isfinite(history[-1]):
            raise ValueError('Non-finite training loss')
        print('epoch',epoch+1,history[-1],flush=True)
    torch.save(dict(state=model.cpu().state_dict(),train=rows,seed=42,loss=history,
                    refined=refine,selective=selective,anchored=anchored,spatial=spatial,
                    pedestrian_parent=hashlib.sha256(pedestrian_parent.read_bytes()).hexdigest() if pedestrian_parent else None,
                    mentor_sha256=mentor_hash if mentor else None,
                    rare_train_count=len(rows)-nmini if rare else 0,
                    vru=vru,training_history=json.loads((folder/'history.json').read_bytes()) if (folder/'history.json').exists() else 0,
                    focus=focus,transpose=transpose,dice_weight=dice_weight,init_sha256=hashlib.sha256(init.read_bytes()).hexdigest() if init else None,
                    teacher_sha256=hashlib.sha256(teacher.read_bytes()).hexdigest() if teacher else None,
                    train_s=perf_counter()-started),path)


def stats(values):
    return dict(zip(('median','p95'), np.percentile(values,[50,95]).tolist()))


def mirror_input(x):
    """Reflect the lateral BEV axis and the corresponding radar velocity."""
    reflected = x.flip(3)
    reflected[:,20].neg_()
    return reflected


class StreamSession:
    """Accept one encoded sensor packet per call. Synchronize by returning CPU labels."""
    def __init__(self, model, capture=False, mirror=False, fused=False):
        self.mirror = mirror
        self.fused = fused
        if fused and not (mirror and capture):
            raise ValueError('Fused labels require paired CUDA capture')
        self.network = model.eval()
        for m in self.network.modules():
            if isinstance(m, nn.Sequential) and len(m)>1 and isinstance(m[1], nn.BatchNorm2d):
                m[0] = torch.nn.utils.fuse_conv_bn_eval(m[0],m[1])
                m[1] = nn.Identity()
        self.network.half().cuda().to(memory_format=torch.channels_last)
        self.graph = None
        if capture:
            self.capture()

    def logits(self, x):
        if not self.mirror:
            return self.network(x)
        pair = self.network(torch.cat((x, mirror_input(x)),dim=0))
        return (pair[:1]+pair[1:].flip(2))*.5

    def classify(self,x):
        if self.fused:
            from .fused_labels import mirror_max
            fuse_updates = self.network.compact_bias is not None
            return mirror_max(self.network(torch.cat((x,mirror_input(x)),dim=0),fuse_updates=fuse_updates))
        return self.logits(x).max(-1).indices.to(torch.uint8)

    @torch.inference_mode()
    def capture(self):
        self.input = torch.zeros(1,24,200,200,device='cuda',dtype=torch.half).contiguous(
            memory_format=torch.channels_last)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self.classify(self.input)
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.labels = self.classify(self.input)

    @torch.inference_mode()
    def stage(self, x):
        """Stage only input features for a fixed recorded replay, never logits."""
        if self.graph is None:
            raise ValueError('Staging requires CUDA graph')
        return torch.from_numpy(x[None]).to(device=self.input.device, dtype=self.input.dtype,
                                             memory_format=torch.channels_last)

    @torch.inference_mode()
    def launch(self, x):
        """Queue inference. Consume the result before the next graph replay."""
        if self.graph is not None:
            self.input.copy_(x if torch.is_tensor(x) else torch.from_numpy(x[None]))
            self.graph.replay()
            return self.labels[0]
        tensor = torch.from_numpy(x[None]).to('cuda',dtype=torch.half,memory_format=torch.channels_last)
        logits = self.logits(tensor)
        return logits.max(-1).indices.to(torch.uint8)[0]

    @torch.inference_mode()
    def predict(self, x):
        return self.launch(x).cpu().numpy()


@torch.inference_mode()
def calibrate_head(model, free_bias, dynamic_bias=0.):
    from .stream_flow import DYNAMIC
    with torch.no_grad():
        bias = model.head[-1].bias.view(16,17)
        bias[:,0] += free_bias
        bias[:,DYNAMIC] += dynamic_bias


@torch.inference_mode()
def replay(path, out, paced=False, forecast=False, free_bias=0., capture=False, robust=False, consensus=False, bridge=False,dynamic_bias=0.,mirror=False,history=0,fused=False):
    from . import stream_flow
    started = perf_counter()
    checkpoint = torch.load(path,map_location='cpu',weights_only=True)
    groups = frames()
    check_training(checkpoint,groups)
    model = StreamNet(spatial=checkpoint.get('spatial',False),lidar_gate=checkpoint.get('lidar_gate',False))
    model.load_state_dict(checkpoint['state'])
    calibrate_head(model,free_bias,dynamic_bias)
    if paced:
        session = StreamSession(model,capture,mirror,fused=fused)
        for _ in range(4):
            session.predict(np.zeros((24,200,200), dtype='f'))
    else:
        model.eval().half().cuda().to(memory_format=torch.channels_last)
    cv2.setNumThreads(1)
    tables = sensors._load_nuscenes_sensor_tables(DATA)
    torch.cuda.synchronize()
    setup_s = perf_counter()-started
    torch.cuda.reset_peak_memory_stats()
    rows, predictions, frozen = [], [], {}
    load_started = perf_counter()
    packets = [read_packet(tables, r['token'],history) for r in groups['validation']] if paced else []
    preload_s = perf_counter()-load_started
    start = perf_counter()
    for i,item in enumerate(groups['validation']):
        due = start + i*.1
        if paced and due > perf_counter():
            sleep(max(0.,due-perf_counter()))
        t0 = perf_counter()
        x, ages = rasterize(tables, item['token'], packets[i] if paced else None)
        t1 = perf_counter()
        if paced:
            labels = session.predict(x)
        else:
            tensor = torch.from_numpy(x[None]).to('cuda',dtype=torch.half,memory_format=torch.channels_last)
            labels = model(tensor).argmax(-1).to(torch.uint8)[0].cpu().numpy()
        if bridge:
            labels = stream_flow.bridge_heights(labels)
        t2 = perf_counter()
        if forecast:
            frozen[item['token']] = stream_flow.rollout(labels,x,robust,consensus)
        t3 = perf_counter()
        predictions.append(labels)
        rows.append(dict(**item,ages_us=ages,prep_ms=1000*(t1-t0),gpu_with_copy_ms=1000*(t2-t1),
                         forecast_ms=1000*(t3-t2),total_ms=1000*(t3-t0),
                         response_ms=1000*(t3-due) if paced else None))
    # Freeze all predictions before reading a single validation annotation.
    np.save(out/'stream-labels.npy',np.stack(predictions),allow_pickle=False)
    counts = {k:np.zeros((17,17),dtype=np.int64) for k in ('all','matched','startup')}
    for row, prediction in zip(rows,predictions):
        gt = sensors._load_anchor_gt(tables,row['token'],GT)
        matrix = occ.confusion_statistics(prediction,gt)
        counts['all'] += matrix
        counts['matched' if row['frame'] else 'startup'] += matrix
    report = dict(analysis_only_no_vehicle_control=True,downstream_allowed=False,
                  review_status='pending_engineer_review',history=history,
                  input=f'causal LiDAR (up to {history+1} scans) + up to 6 cameras and 5 radars',
                  device=torch.cuda.get_device_name(), setup_s=setup_s,
                  peak_mib=torch.cuda.max_memory_allocated()/2**20,
                  seed=checkpoint['seed'],train_frames=len(checkpoint['train']),train_s=checkpoint['train_s'],
                  mirror=mirror,focus=checkpoint.get('focus',False),
                  vru=checkpoint.get('vru',False),radar_shrink=stream_flow.RADAR_SHRINK,
                  local_radar=stream_flow.LOCAL_RADAR,mentor_sha256=checkpoint.get('mentor_sha256'),
                  weighted_radar=stream_flow.WEIGHTED_RADAR,depth_support=stream_flow.DEPTH_SUPPORT,
                  guard_neighbors=stream_flow.GUARD_NEIGHBORS,
                  edge_guard=stream_flow.EDGE_GUARD,
                  init_sha256=checkpoint.get('init_sha256'),refined=checkpoint.get('refined',False),
                  selective=checkpoint.get('selective',False),
                  anchored=checkpoint.get('anchored',False),adaptive_radar=stream_flow.ADAPTIVE_RADAR,
                  spatial=checkpoint.get('spatial',False),motion_guard=stream_flow.MOTION_GUARD,
                  pedestrian_parent=checkpoint.get('pedestrian_parent'),propagate=stream_flow.PROPAGATE,
                  foliage_filter=stream_flow.FOLIAGE_FILTER,
                  lidar_gate=checkpoint.get('lidar_gate',False),
                  diagonal=stream_flow.DIAGONAL,
                  extended=stream_flow.EXTENDED,thin_filter=stream_flow.THIN_FILTER,
                  refinement_loss=checkpoint.get('v12_loss',checkpoint.get('v11_loss',checkpoint.get('v10_loss'))),
                  radar_sigma=stream_flow.RADAR_SIGMA,persistent_margin=stream_flow.PERSISTENT_MARGIN,
                  slow_fill=stream_flow.SLOW_FILL,geometry=stream_flow.GEOMETRY,
                  vehicle_margin=stream_flow.VEHICLE_MARGIN,
                  fused_labels=fused,
                  free_bias=free_bias,dynamic_bias=dynamic_bias,cuda_graph=capture, robust_radar=robust,consensus=consensus,bridge=bridge,
                  dice_weight=checkpoint.get('dice_weight',0.),teacher_sha256=checkpoint.get('teacher_sha256'),
                  training_loss=checkpoint['loss'],parameters=sum(p.numel() for p in model.parameters()),
                  sha256=hashlib.sha256(path.read_bytes()).hexdigest(),frames=rows,
                  timing_ms={k:stats([r[k] for r in rows[1:]]) for k in ('prep_ms','gpu_with_copy_ms','total_ms')},
                  warm_missed_100ms=sum(r['total_ms']>100 for r in rows[1:]),
                  metrics={k:occ.summarize(c) for k,c in counts.items()})
    if paced:
        report['schedule'] = dict(hz=10, source='encoded packets in RAM, all decoding timed',
                                  preload_s=preload_s, raw_bytes=sum(len(b) for p in packets for b in p.values()),
                                  missed=sum(r['response_ms']>100 for r in rows),
                                  response_ms=stats([r['response_ms'] for r in rows]))
    if forecast:
        report['timing_ms']['forecast_ms'] = stats([r['forecast_ms'] for r in rows[1:]])
        report['future'] = stream_flow.evaluate(frozen,audit_alerts=os.getenv('URBAN_AUDIT_ALERTS')=='1')
    (out/'stream.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report['timing_ms'],report['metrics']['all']['semantic_miou'],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features',type=Path, help='Train before replay using this mini_train cache')
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=24)
    parser.add_argument('--teacher',type=Path)
    parser.add_argument('--dice-weight',type=float,default=0.)
    parser.add_argument('--robust-radar',action='store_true')
    parser.add_argument('--consensus',action='store_true')
    parser.add_argument('--bridge',action='store_true')
    parser.add_argument('--transpose',action='store_true')
    parser.add_argument('--focus',action='store_true',help='Sample additional foreground crops from training labels')
    parser.add_argument('--mirror',action='store_true')
    parser.add_argument('--history',type=int,choices=range(4),default=0)
    parser.add_argument('--vru',action='store_true',help='Balance bicycle, motorcycle and pedestrian training crops')
    parser.add_argument('--rare',type=Path,help='Supplement mini with verified train-only VRU samples')
    parser.add_argument('--mentor',type=Path,help='Distill matching VRU and Rare checkpoints during training')
    parser.add_argument('--refine',action='store_true',help='Fine-tune Student with class margins and mined negatives')
    parser.add_argument('--selective',action='store_true',help='Update only the three VRU output rows per height')
    parser.add_argument('--anchored',action='store_true',help='Preserve correct v1 decisions during selective training')
    parser.add_argument('--spatial',action='store_true',help='Train bounded local corrections to the frozen VRU scores')
    parser.add_argument('--pedestrian-parent',type=Path,help='Refit only the v5 pedestrian projection')
    parser.add_argument('--free-bias',type=float,default=0.)
    parser.add_argument('--dynamic-bias',type=float,default=0.)
    parser.add_argument('--cuda-graph',action='store_true')
    parser.add_argument('--init',type=Path)
    parser.add_argument('--paced',action='store_true',help='Replay encoded packets at 10 Hz with fused CUDA kernels')
    parser.add_argument('--forecast',action='store_true',help='Include radar flow and three forecasts in timed results')
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    if (args.mirror or args.history) and not args.paced:
        parser.error('Mirror inference and history require --paced')
    if args.cuda_graph and not args.paced:
        parser.error('CUDA graph requires --paced')
    if args.mentor and not (args.features and args.init and args.rare):
        parser.error('--mentor needs --features --init --rare')
    args.out.mkdir(parents=True,exist_ok=False)
    if args.features:
        if args.checkpoint.exists() or args.epochs<1:
            parser.error('Use a fresh checkpoint and at least one epoch for training')
        if args.focus and args.vru:
            parser.error('Select one crop sampler')
        train(args.features,args.checkpoint,args.epochs,args.teacher,args.init,args.dice_weight,args.transpose,args.focus,vru=args.vru,rare=args.rare,mentor=args.mentor,refine=args.refine,selective=args.selective,anchored=args.anchored,spatial=args.spatial,pedestrian_parent=args.pedestrian_parent)
        torch.cuda.empty_cache()
    replay(args.checkpoint,args.out,args.paced,args.forecast,args.free_bias,args.cuda_graph,args.robust_radar,args.consensus,args.bridge,args.dynamic_bias,args.mirror,args.history)
