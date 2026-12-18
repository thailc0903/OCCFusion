"""Optional CUDA fast path for paired FP16 logits in recorded live replay."""
import torch
import triton
import triton.language as tl


@triton.jit
def _update(z, delta, bonus, bias, residual, size: tl.constexpr):
    voxel = tl.program_id(0)*size + tl.arange(0,size)
    for i in tl.static_range(3):
        slot = voxel*17 + (2 if i==0 else 5+i)
        value = tl.load(z+slot) + tl.load(delta+voxel*3+i)
        if i==2:
            value = value + tl.load(bonus+voxel//16)
        value = value + tl.load(bias+(voxel//16)*3+i)
        tl.store(z+slot,value+tl.load(residual+voxel*3+i))


def update_vru(z,delta,bonus,bias,residual):
    if z.shape[0] not in (1,2) or z.shape[1:]!=(200,200,16,17) or not z.is_contiguous():
        raise ValueError('Unexpected logit storage')
    _update[(z.shape[0]*200*200*16//128,)](z,delta.contiguous(),bonus.contiguous(),
                                   bias.contiguous(),residual.contiguous(),128)
    return z


@triton.jit
def _mirror_max(pair, out, width: tl.constexpr, rows: tl.constexpr, mirrored: tl.constexpr):
    # Each program handles contiguous voxels within a single BEV column.
    voxel = tl.program_id(0)*rows + tl.arange(0,rows)
    cls = tl.arange(0,32)
    reflected = voxel + (width-1-2*((voxel//16)%width))*16 + width*width*16
    a = tl.load(pair + voxel[:,None]*17 + cls[None,:],cls[None,:]<17,other=-float('inf'))
    if mirrored:
        b = tl.load(pair + reflected[:,None]*17 + cls[None,:],cls[None,:]<17,other=-float('inf'))
        avg = ((a+b).to(tl.float32)*0.5).to(tl.float16)
    else:
        avg = a
    best = tl.max(avg,1)
    index = tl.min(tl.where(avg==best[:,None],cls[None,:],32),1)
    tl.store(out+voxel,index)


def mirror_max(pair):
    if pair.shape!=(2,200,200,16,17) or pair.dtype!=torch.float16 or not pair.is_contiguous():
        raise ValueError('Expected contiguous paired 200x200 FP16 logits')
    out = torch.empty((1,200,200,16),device=pair.device,dtype=torch.uint8)
    _mirror_max[(out.numel()//128,)](pair,out,200,128,True)
    return out


def single_max(logits):
    if logits.shape!=(1,200,200,16,17) or logits.dtype!=torch.float16 or not logits.is_contiguous():
        raise ValueError('Expected contiguous single-pass FP16 logits')
    out = torch.empty(logits.shape[:-1],device=logits.device,dtype=torch.uint8)
    _mirror_max[(out.numel()//128,)](logits,out,200,128,False)
    return out
