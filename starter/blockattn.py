"""Block-causal GQA for verification and sliding-window attention for drafting."""
import torch
import triton
import triton.language as tl


@triton.jit
def _qk_append(QKV, QNorm, KNorm, Cos, Sin, Pos, Queries, Keys, Values,
               STRIDE: tl.constexpr, EPS: tl.constexpr, S: tl.constexpr):
    row = tl.program_id(0)
    r = row // 7
    b = r // S
    head = row % 7
    k = tl.arange(0,128)
    p = tl.load(Pos+r).to(tl.int32)
    qptr = QKV + (r*8 + head) * 128
    x = tl.load(qptr + k).to(tl.float32)
    weight = tl.load(tl.where(head == 6, KNorm+k, QNorm+k))
    inv = tl.rsqrt(tl.sum(x*x,0) / 128. + EPS)
    norm = (x * inv * weight).to(tl.bfloat16)
    # The first 32 coordinates split into two halves (partial RoPE).
    other = k ^ 16
    y = tl.load(qptr + other).to(tl.float32)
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
        tl.store(Values + dst, tl.load(qptr+128+k))
    else:
        tl.store(Queries + (r*6 + head)*128 + k, out)


@triton.jit
def _partial(Q, K, V, Pos, Parts, Stats, N:tl.constexpr,
             STRIDE:tl.constexpr, B:tl.constexpr,
             S:tl.constexpr, WINDOW:tl.constexpr):
    pid = tl.program_id(0)
    bh = pid // N
    r = bh // 6
    b = r // S
    start = (pid % N) * B
    end = tl.load(Pos+r).to(tl.int32) + 2
    shift = tl.maximum(0,end-1-WINDOW) if WINDOW else 0
    end -= shift
    if start < end:
        rows = start + tl.arange(0,B)
        d = tl.arange(0,128)
        q = tl.load(Q+bh*128+d).to(tl.float32)
        # Always keep index zero as the global sink, including during SWA.
        keys = tl.where(rows==0,0,rows+shift)
        off = (b*STRIDE + keys[:,None])*128 + d[None,:]
        valid = rows < end
        k = tl.load(K+off,valid[:,None],0.).to(tl.float32)
        v = tl.load(V+off,valid[:,None],0.).to(tl.float32)
        dots = tl.sum(q[None,:]*k,1) * 0.12751743082459868
        score = tl.where(valid,dots,-float('inf'))
        m = tl.max(score,0)
        prob = tl.exp2(score - m)
        den = tl.sum(prob,0)
        value = tl.sum(v*prob[:,None],0)
        tl.store(Parts+pid*128+d,value)
        tl.store(Stats+pid*2,m)
        tl.store(Stats+pid*2+1,den)


@triton.jit
def _merge(Parts, Stats, Pos, Out, N:tl.constexpr, BN:tl.constexpr,
           B:tl.constexpr, WINDOW:tl.constexpr):
    bh = tl.program_id(0)
    d = tl.arange(0,128)
    t = tl.arange(0,BN)
    end = tl.load(Pos + bh//6).to(tl.int32) + 2
    if WINDOW:
        end = tl.minimum(end,WINDOW+1)
    mask = (t*B < end) & (t < N)
    i = bh*N + t
    m = tl.load(Stats+i*2,mask,-float("inf"))
    z = tl.load(Stats+i*2+1,mask,0.)
    hv = tl.load(Parts+i[:,None]*128+d[None,:],mask[:,None],0.)
    scale = tl.exp2(m - tl.max(m,0))
    result = tl.sum(hv*scale[:,None],0) / tl.sum(z*scale,0)
    tl.store(Out+bh*128+d,result)


def attention(qkv,l,cos,sin,pos,ck,cv,cap,eps,s=1,window=0):
    b = len(qkv)
    stride = ck.stride(0)//128
    q = qkv.new_empty(b,6,128)
    _qk_append[(b*7,)](qkv,l["q_norm"],l["k_norm"],cos,sin,pos,q,ck,cv,
                       stride,eps,s,num_warps=1)
    size = 64
    n = triton.cdiv((min(cap,window) if window else cap)+1,size)
    parts = torch.empty((b*6*n,128),device=q.device,dtype=torch.float32)
    stats = torch.empty((b*6*n,2),device=q.device,dtype=torch.float32)
    _partial[(b*6*n,)](q,ck,cv,pos,parts,stats,n,stride,size,s,window,num_warps=4)
    out = qkv.new_empty(b,768)
    _merge[(b*6,)](parts,stats,pos,out,n,triton.next_power_of_2(n),size,window,
                   num_warps=4 if n<32 else 8)
    return out
