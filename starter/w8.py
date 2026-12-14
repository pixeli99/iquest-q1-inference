"""Symmetric per-row INT8 conversion for BF16 tensors."""
import torch
import triton
import triton.language as tl


@triton.jit
def _quant(X,Y,Scale,H:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)
    d=tl.arange(0,B)
    x=tl.load(X+i*H+d,d<H,0.).to(tl.float32)
    s=tl.maximum(tl.max(tl.abs(x),0),1e-12)/127.
    q=tl.where(x>=0, x/s+0.5, x/s-0.5).to(tl.int8)
    tl.store(Y+i*H+d,q,d<H)
    tl.store(Scale+i,s)


def quantize(w):
    assert w.is_contiguous()
    h=w.shape[-1]
    n=w.numel()//h
    q=torch.empty_like(w,dtype=torch.int8)
    s=torch.empty((n,),device=w.device,dtype=torch.float32)
    _quant[(n,)](w,q,s,h,triton.next_power_of_2(h),num_warps=8 if h>1024 else 2)
    return q,s
