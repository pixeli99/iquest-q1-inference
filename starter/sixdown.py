"""Pack four signed 6-bit weights into three bytes for DP4A.
The high six bits of every code byte hold a left-shifted weight.
The last weight is distributed among the low two bits of those bytes.
"""
import torch
import triton
import triton.language as tl
from starter.dp4 import _dot4


def planes6(q,width):
    n=q.numel()//width
    q=q.reshape(n,3,4,width//12)
    tail=q[:,:,3]
    tx=torch.stack([(tail>>(2*i))&3 for i in range(3)],dim=2)
    return ((q[:,:,:3]<<2) | tx).contiguous().view(n,-1)


def pack_rows(w):
    width=w.size(-1)
    assert width in (3072,192)
    x=w.view(-1,width).float()
    scale=x.abs().amax(1).clamp_min(1e-12)/31.
    q=(x/scale[:,None]).round().clamp(-31,31).to(torch.int8)
    code=planes6(q,width)
    return code.view(torch.int32),scale/4.


@triton.jit
def _quartets(ptr,STEP:tl.constexpr):
    a=tl.load(ptr)
    b=tl.load(ptr+STEP)
    c=tl.load(ptr+2*STEP)
    mask:tl.constexpr=-50529028
    last=((a&0x03030303)<<2)|((b&0x03030303)<<4)|((c&0x03030303)<<6)
    return (a&mask,b&mask,c&mask,last)


@triton.jit
def _down6(X,XL,SX,W,SW,Idx,Mix,Out,B:tl.constexpr):
    tok=tl.program_id(1)
    row=tl.program_id(0)*B+tl.arange(0,B)
    off=tok*8+tl.arange(0,8)
    ids=tl.load(Idx+off)
    mix=tl.load(Mix+off)
    k=tl.arange(0,4)
    a=tl.full((8,B,4),0,tl.int32)
    ar=tl.full((8,B,4),0,tl.int32)
    for j in tl.static_range(3):
        group=ids*(3072//B)+tl.program_id(0)
        u=tl.arange(0,B)
        ptr=W+((group[:,None,None]*9+j*3)*B+u[None,:,None])*4+k[None,None,:]
        w=_quartets(ptr,B*4)
        for h in tl.static_range(4):
            p=off[:,None]*48+k[None,:]+j*16+h*4
            x=tl.broadcast_to(tl.load(X+p)[:,None,:],(8,B,4))
            y=tl.broadcast_to(tl.load(XL+p)[:,None,:],(8,B,4))
            a=_dot4(x,w[h],a)
            ar=_dot4(y,w[h],ar)
    sv=tl.load(SX+off)
    sw=tl.load(SW+ids[:,None]*3072+row[None,:])
    total=tl.sum(a,2).to(tl.float32)+tl.sum(ar,2).to(tl.float32)/254.
    y=(total*sw*sv[:,None]).to(tl.bfloat16).to(tl.float32)
    tl.store(Out+tok*3072+row,tl.sum(y*mix[:,None],0))


def downtile6(q,w,idx,mix,out,b=16,warps=4):
    _down6[(3072//b,len(out))](*q,*w,idx,mix,out,b,num_warps=warps)
    return out


def tile_code(code,b):
    # A warp working on B consecutive rows sees adjacent groups of words.
    assert 3072%b==0 and code.size(-1)==36
    return code.view(-1,b,9,4).transpose(1,2).contiguous().view(-1,36)


def pack(w):
    # Limit transient FP32 buffers to one small subset of experts.
    assert w.shape==(256,3072,192)
    packed=[pack_rows(v) for v in w.split(8)]
    code,scale=(torch.cat(xs,dim=0) for xs in zip(*packed))
    return tile_code(code,16),scale
