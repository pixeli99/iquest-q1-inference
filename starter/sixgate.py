"""Three 1024-column groups per expert gate/up row, 6 bits per coefficient.

The two activation bytes use independent integer accumulators. Each group
is scaled before adding it to the other groups. The short verifier uses
DP4A and prefill uses tensor-core integer tiles on the same packed rows.
"""
import torch
import triton
import triton.language as tl
from starter import dp4
from starter.dp4 import _dot4
from starter.sixdown import planes6,_quartets


def _fit(w):
    n=w.numel()//3072
    x=w.view(n,3,1024).float()
    peak=x.abs().amax(-1,keepdim=True).clamp_min(1e-12)
    scale=peak/31.
    q=(x/scale).round().clamp(-31,31)
    loss=(q*scale-x).square().sum(-1,keepdim=True)
    # All candidates and their least-squares scales depend on weights alone.
    for factor in (.98,.945,.9,.845):
        trial=(x/(peak*(factor/31.))).round().clamp(-31,31)
        s=(x*trial).sum(-1,keepdim=True)/trial.square().sum(-1,keepdim=True).clamp_min(1.)
        error=(trial*s-x).square().sum(-1,keepdim=True)
        keep=error<loss
        q=torch.where(keep,trial,q)
        scale=torch.where(keep,s,scale)
        loss=torch.minimum(loss,error)
    code=planes6(q.to(torch.int8),3072).view(torch.int32)
    return code,scale.reshape(n,3)/4.


def pack(w):
    assert w.shape==(256,384,3072)
    rows=[_fit(v) for v in w.split(8)]
    code,scales=(torch.cat(xs,0) for xs in zip(*rows))
    return code,scales.T.contiguous().flatten()


@triton.jit
def _gate(X,XL,SX,W,SW,Idx,Out,B:tl.constexpr):
    r=tl.program_id(1)
    e=tl.load(Idx+r)
    row=tl.program_id(0)*B+tl.arange(0,B)
    k=tl.arange(0,64)
    g0=tl.full((B,64),0.,tl.float32)
    u0=tl.full((B,64),0.,tl.float32)
    for j in tl.static_range(3):
        a=tl.full((B,64),0,tl.int32)
        b=tl.full((B,64),0,tl.int32)
        ar=tl.full((B,64),0,tl.int32)
        br=tl.full((B,64),0,tl.int32)
        t=k+j*192
        ptr=W+(e*384+row[:,None])*576+t[None,:]
        fw=_quartets(ptr,64)
        gw=_quartets(ptr+192*576,64)
        for h in tl.static_range(4):
            index=r//8*768+k+j*256+h*64
            x=tl.broadcast_to(tl.load(X+index)[None,:],(B,64))
            y=tl.broadcast_to(tl.load(XL+index)[None,:],(B,64))
            a=_dot4(x,fw[h],a)
            b=_dot4(x,gw[h],b)
            ar=_dot4(y,fw[h],ar)
            br=_dot4(y,gw[h],br)
        sa=tl.load(SW+j*(256*384)+e*384+row)
        sb=tl.load(SW+j*(256*384)+e*384+192+row)
        g0+=(a.to(tl.float32)+ar.to(tl.float32)/254.)*sa[:,None]
        u0+=(b.to(tl.float32)+br.to(tl.float32)/254.)*sb[:,None]
    xs=tl.load(SX+r//8)
    g=(tl.sum(g0,1)*xs).to(tl.bfloat16).to(tl.float32)
    u=(tl.sum(u0,1)*xs).to(tl.bfloat16).to(tl.float32)
    act=(g*tl.sigmoid(g)).to(tl.bfloat16).to(tl.float32)
    tl.store(Out+r*192+row,act*u)


def project(q,w,idx,out):
    b,warps=4,1
    assert w[1].numel()==3*256*384
    _gate[(192//b,len(idx)*8)](*q,*w,idx,out,b,num_warps=warps)
    return out


@triton.jit
def _prefill(X,Low,SX,W,SW,Plan,Out,
              M:tl.constexpr,N:tl.constexpr,K:tl.constexpr):
    slot=tl.program_id(1)*3
    e=tl.load(Plan+slot)
    cols=tl.program_id(0)*N+tl.arange(0,N)
    start=tl.load(Plan+slot+1)
    end=tl.load(Plan+slot+2)
    d=tl.arange(0,K)
    if start<end:
        r=start+tl.arange(0,M)
        total=tl.full((M,N),0.,tl.float32)
        for block in range(3):
            acc=tl.full((M,N),0,tl.int32)
            err=tl.full((M,N),0,tl.int32)
            for j in tl.static_range(256//K):
                off=j*K+d
                ptr=W+(e*384+cols[:,None])*2304+block*768+off[None,:]
                a=tl.load(ptr)
                b=tl.load(ptr+256)
                c=tl.load(ptr+512)
                last=((a&3)<<2)|((b&3)<<4)|((c&3)<<6)
                tiles=(a&-4,b&-4,c&-4,last)
                for h in tl.static_range(4):
                    k=block*1024+h*256+off
                    p=r[:,None]*3072+k[None,:]
                    x=tl.load(X+p,r[:,None]<end,0)
                    y=tl.load(Low+p,r[:,None]<end,0)
                    w=tiles[h].to(tl.int8)
                    acc=tl.dot(x,tl.trans(w),acc,out_dtype=tl.int32)
                    err=tl.dot(y,tl.trans(w),err,out_dtype=tl.int32)
            sw=tl.load(SW+block*256*384+e*384+cols)
            v=acc.to(tl.float32)+err.to(tl.float32)/254.
            total+=v*sw[None,:]
        sa=tl.load(SX+r,r<end,0.)
        tl.store(Out+r[:,None]*384+cols[None,:],total*sa[:,None],r[:,None]<end)


def prefill(x,fc,plan):
    n,k,warps,stages=64,128,4,2
    w,sw=fc
    assert x.shape[1]==3072 and w.shape==(256*384,576)
    assert sw.numel()==3*256*384
    a,b,s=dp4.split(x)
    z=x.new_empty((len(x),384))
    _prefill[(384//n,len(plan))](a.view(torch.int8),b.view(torch.int8),s,
        w.view(torch.int8),sw,plan,z,16,n,k,num_warps=warps,num_stages=stages)
    return z
