"""BF16 projections for short batches, optionally split along K."""
import torch
import triton
import triton.language as tl


@triton.jit
def _tiny(Input,Weight,Dest,Rows:tl.constexpr,Cols:tl.constexpr,Dim:tl.constexpr,
          NC:tl.constexpr,K:tl.constexpr,P:tl.constexpr):
    r=tl.arange(0,16)
    n=tl.program_id(0)*NC+tl.arange(0,NC)
    split=tl.program_id(1)
    k=split*(Dim//P)+tl.arange(0,K)
    value=tl.full((16,NC),0.,tl.float32)
    for step in range(Dim//P//K):
        off=k+step*K
        x=tl.load(Input+r[:,None]*Dim+off[None,:],r[:,None]<Rows,0.)
        w=tl.load(Weight+n[:,None]*Dim+off[None,:])
        value=tl.dot(x,tl.trans(w),value)
    tl.store(Dest+(split*Rows+r[:,None])*Cols+n[None,:],value,r[:,None]<Rows)


def qkv(x,w):
    b,d=x.shape
    assert b<=16 and d==3072 and w.shape==(1024,d)
    assert x.is_contiguous() and w.is_contiguous()
    partial=x.new_empty((8,b,1024),dtype=torch.float32)
    _tiny[(64,8)](x,w,partial,b,1024,d,16,128,8,num_warps=1,num_stages=3)
    return partial


def output(x,w,out):
    b,d=x.shape
    assert b<=16 and d==768 and w.shape==(3072,d)
    assert x.is_contiguous() and w.is_contiguous()
    if out is None:
        out=x.new_empty((b,3072))
    _tiny[(192,1)](x,w,out,b,3072,d,16,128,1,num_warps=2,num_stages=3)
    return out
