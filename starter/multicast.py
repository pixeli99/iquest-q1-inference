"""Hardware reduction and residual update for short target verification.

Use private buffers alternating between the output and feed-forward
projections. The barrier on one buffer ensures all ranks have finished
reading the other before the next write. Each verification step is a
whole sequence of pairs on the same stream. Other paths have separate
collective storage.
"""
import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit
def _multicast(base,word):
    addr=base+word.to(tl.int64)*16
    return tl.inline_asm_elementwise(
        asm="multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0,$1,$2,$3}, [$4];",
        constraints="=r,=r,=r,=r,l",args=[addr],
        dtype=(tl.int32,tl.int32,tl.int32,tl.int32),is_pure=False,pack=1)


@triton.jit
def _unpack(quad):
    a,b,c,d=quad
    # tl.join inserts a minor dimension, so pair even words first.
    p=tl.join(tl.join(a,c),tl.join(b,d))
    low=(p<<16).to(tl.float32,bitcast=True)
    high=(p&-65536).to(tl.float32,bitcast=True)
    return tl.reshape(tl.join(low,high),(4096,))


@triton.jit
def _residual(X, Base, ProjNorm, Weight, Residual, Hidden,
               SCALE: tl.constexpr, NORMALIZE_ADD: tl.constexpr,
               H: tl.constexpr, EPS: tl.constexpr):
    k = tl.arange(0,4096)
    mask = k < H
    off = tl.program_id(0) * H + k
    x = tl.load(X + off,mask,0.).to(tl.float32)
    # Each multicast instruction always reads exactly 16 aligned bytes.
    # Duplicate a valid word in inactive lanes to keep all reads in bounds.
    word=tl.arange(0,512)
    index=tl.program_id(0)*384+tl.where(word<384,word,0)
    quad=_multicast(Base,index)
    add=tl.where(mask,_unpack(quad),0.)
    if NORMALIZE_ADD:
        a = tl.load(ProjNorm + k,mask,0.).to(tl.float32)
        add = (add * tl.rsqrt(tl.sum(add*add,0) / H + EPS) * a).to(tl.bfloat16).to(tl.float32)
    if SCALE != 1.:
        add = (add * SCALE).to(tl.bfloat16).to(tl.float32)
    r = (x + add).to(tl.bfloat16)
    f = r.to(tl.float32)
    w = tl.load(Weight + k,mask,0.).to(tl.float32)
    n = f * tl.rsqrt(tl.sum(f*f,0) / H + EPS) * w
    tl.store(Residual + off,r,mask)
    tl.store(Hidden + off,n,mask)


def reduce_normalize(x, handle, proj_norm, weight, scale, eps, num=8):
    assert x.is_contiguous() and x.size(1)==3072 and x.dtype==torch.bfloat16
    assert handle.multicast_ptr%16==0 and handle.multicast_ptr>0
    y = torch.empty_like(x)
    h = torch.empty_like(x)
    pn = proj_norm if proj_norm is not None else weight
    _residual[(x.shape[0],)](x,handle.multicast_ptr,pn,weight,y,h,scale,proj_norm is not None,
                             3072,eps,num_warps=num)
    return y,h


class AlternatingReduce:
    def __init__(self,dev,shapes=(4,8),warps=4):
        import torch.distributed._symmetric_memory as sym
        self.pairs={}
        self.warps=warps
        group=dist.group.WORLD
        for n in shapes:
            for kind in (0,1):
                buf=sym.empty((n,3072),dtype=torch.bfloat16,device=dev)
                h=sym.rendezvous(buf,group=group)
                self.pairs[n,kind]=buf,h
        ok=all(isinstance(h.multicast_ptr,int) and h.multicast_ptr>0 and h.multicast_ptr%16==0
               for buf,h in self.pairs.values())
        ready=torch.tensor(int(ok),device=dev)
        dist.all_reduce(ready,op=dist.ReduceOp.MIN)
        self.supported=bool(ready.item())

    def work(self,n,kind):
        return self.pairs[n,kind][0]

    def skip(self,kind,x,z,proj,weight,scale,eps):
        buf,h=self.pairs[len(x),kind]
        if z is not buf:buf.copy_(z)
        h.barrier(channel=1,timeout_ms=120000)
        return reduce_normalize(x,h,proj,weight,scale,eps,self.warps)
