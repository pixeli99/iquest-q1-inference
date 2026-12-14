"""Small grouped integer matmuls. Reuse the in-memory weight representation."""
import torch
import triton
import triton.language as tl
from starter import dp4,kernels,sixgate


@triton.jit
def _tiles(End, Plan, M:tl.constexpr, G:tl.constexpr):
    # The e-th expert starts at floor((start[e]+(M-1)*e)/M).
    # This reserves at least ceil(count[e]/M) blocks independently of
    # the previous expert's remainder. Unneeded blocks get a zero mask.
    e=tl.arange(0,256)
    last=(tl.load(End+e)+(M-1)*(e+1))//M
    idx=tl.program_id(0)*G+tl.arange(0,G)
    owner=tl.sum((idx[:,None]>=last[None,:]).to(tl.int32),1)
    start=tl.load(End+owner-1,owner>0,0)
    end=tl.load(End+owner,owner<256,0)
    row=start+M*(idx-(start+(M-1)*owner)//M)
    tl.store(Plan+idx*3,owner)
    tl.store(Plan+idx*3+1,row)
    tl.store(Plan+idx*3+2,end)


def arrange(end,total,m=16):
    n=(total+(m-1)*256)//m
    assert n%8==0
    plan=end.new_empty((n,3))
    _tiles[(n//8,)](end,plan,m,8,num_warps=4)
    return plan


@triton.jit
def _group(X,Low,SX,W,SW,Plan,Out,D:tl.constexpr,O:tl.constexpr,
           M:tl.constexpr,N:tl.constexpr,K:tl.constexpr):
    slot=tl.program_id(1)*3
    expert=tl.load(Plan+slot)
    col=tl.program_id(0)*N+tl.arange(0,N)
    start=tl.load(Plan+slot+1)
    end=tl.load(Plan+slot+2)
    d=tl.arange(0,K)
    if start<end:
        r=start+tl.arange(0,M)
        acc=tl.full((M,N),0,tl.int32)
        err=tl.full((M,N),0,tl.int32)
        for j in range(0,D,K):
            k=j+d
            ptr=r[:,None]*D+k[None,:]
            x=tl.load(X+ptr,r[:,None]<end,0)
            w=tl.load(W+(expert*O+col[:,None])*D+k[None,:])
            acc=tl.dot(x,tl.trans(w),acc,out_dtype=tl.int32)
            y=tl.load(Low+ptr,r[:,None]<end,0)
            err=tl.dot(y,tl.trans(w),err,out_dtype=tl.int32)
        sa=tl.load(SX+r,r<end,0.)
        sw=tl.load(SW+expert*O+col)
        v=acc.to(tl.float32)
        v=v+err.to(tl.float32)/254.
        a=v*sw[None,:]*sa[:,None]
        tl.store(Out+r[:,None]*O+col[None,:],a,r[:,None]<end)


def call(x,w,plan,block,k):
    r,d=x.shape
    a,b,s=dp4.split(x)
    w,sw=w
    out=w.size(1)
    assert w.shape==(256,out,d) and out%block==0 and d%k==0
    z=x.new_empty((r,out))
    _group[(out//block,len(plan))](a.view(torch.int8),b.view(torch.int8),s,w,sw,plan,z,
       d,out,16,block,k,num_warps=2,num_stages=3)
    return z


def tiled_moe(x,l,indices,mix,base):
    t=len(x)
    chosen,perm=torch.sort(indices.flatten())
    end=torch.searchsorted(chosen,base.bounds,out_int32=True)
    plan=arrange(end,t*8)
    inverse=torch.empty_like(perm)
    inverse.scatter_(0,perm,base.order[:t*8])
    inp=x.index_select(0,perm//8)
    if l['gate_bits']==6:
        u=sixgate.prefill(inp,l['fq'],plan)
    else:
        u=call(inp,l['fq'],plan,64,128)
    gate,up=u.chunk(2,dim=-1)
    act=torch.nn.functional.silu(gate)*up
    y=call(act,l['dq'],plan,128,64)
    out=torch.empty_like(x)
    kernels._combine[(12,t)](y,inverse,mix,out,3072,8,256)
    return out
