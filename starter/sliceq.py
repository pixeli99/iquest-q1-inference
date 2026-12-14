"""Reduce independent QKV inner-dimension tiles directly in the RoPE kernel."""
import torch
import triton
import triton.language as tl
from starter.blockattn import _partial,_merge


@triton.jit
def _read(base,ix,Pitch:tl.constexpr,Parts:tl.constexpr):
    split=tl.arange(0,Parts)
    values=tl.load(base+ix[None,:]+split[:,None]*Pitch)
    return tl.sum(values,0).to(tl.bfloat16)


@triton.jit
def _qk_append(QKV, QNorm, KNorm, Cos, Sin, Pos, Queries, Keys, Values,
               STRIDE: tl.constexpr, EPS: tl.constexpr, S: tl.constexpr,
               PITCH: tl.constexpr, PARTS: tl.constexpr):
    row = tl.program_id(0)
    r = row // 7
    b = r // S
    head = row % 7
    k = tl.arange(0,128)
    p = tl.load(Pos+r).to(tl.int32)
    qptr = QKV + (r*8 + head) * 128
    x = _read(qptr,k,PITCH,PARTS).to(tl.float32)
    weight = tl.load(tl.where(head == 6, KNorm+k, QNorm+k))
    inv = tl.rsqrt(tl.sum(x*x,0) / 128. + EPS)
    norm = (x * inv * weight).to(tl.bfloat16)
    # The first 32 coordinates split into two halves (partial RoPE).
    other = k ^ 16
    y = _read(qptr,other,PITCH,PARTS).to(tl.float32)
    wy = tl.load(tl.where(head == 6, KNorm+other, QNorm+other))
    paired = (y * inv * wy).to(tl.bfloat16).to(tl.float32)
    c = tl.load(Cos + p*32 + k,k<32,1.).to(tl.float32)
    s = tl.load(Sin + p*32 + k,k<32,0.).to(tl.float32)
    a = (norm.to(tl.float32) * c).to(tl.bfloat16)
    d = (tl.where(k<16,-paired,paired) * s).to(tl.bfloat16)
    out = a.to(tl.float32) + d.to(tl.float32)
    if head == 6:
        dst = (b * STRIDE + p+1) * 128 + k
        tl.store(Keys + dst, out)
        tl.store(Values + dst, _read(qptr+128,k,PITCH,PARTS))
    else:
        tl.store(Queries + (r*6 + head)*128 + k, out)


def attention(qkv,l,cos,sin,pos,ck,cv,cap,eps,s,window=0,warps=2):
    slices,b,dim = qkv.shape
    stride = ck.stride(0)//128
    q = ck.new_empty(b,6,128)
    _qk_append[(b*7,)](qkv,l["q_norm"],l["k_norm"],cos,sin,pos,q,ck,cv,
                       stride,eps,s,b*dim,slices,num_warps=warps)
    size = 64
    n = triton.cdiv((min(cap,window) if window else cap)+1,size)
    parts = torch.empty((b*6*n,128),device=q.device,dtype=torch.float32)
    stats = torch.empty((b*6*n,2),device=q.device,dtype=torch.float32)
    _partial[(b*6*n,)](q,ck,cv,pos,parts,stats,n,stride,size,s,window,num_warps=4)
    out = ck.new_empty(b,768)
    _merge[(b*6,)](parts,stats,pos,out,n,triton.next_power_of_2(n),size,window,
                   num_warps=4 if n<32 else 8)
    return out
