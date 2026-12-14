"""Two signed-byte terms preserve the input precision for DP4A dots."""
import torch
import triton
import triton.language as tl

@triton.jit
def _split(X, Hi, Lo, Scale, H:tl.constexpr, B:tl.constexpr):
    row=tl.program_id(0)
    j=tl.arange(0,B)
    ix=row*H+j
    x=tl.load(X+ix,j<H,0.).to(tl.float32)
    scale=tl.maximum(tl.max(tl.abs(x),0),1e-12)/127.
    y=x/scale
    high=tl.where(y>=0.,y+0.5,y-0.5).to(tl.int8)
    residual=(y-high.to(tl.float32))*254.
    low=tl.where(residual>=0.,residual+0.5,residual-0.5).to(tl.int8)
    tl.store(Hi+ix,high,j<H)
    tl.store(Lo+ix,low,j<H)
    tl.store(Scale+row,scale)


def split(x):
    t,h=x.shape
    hi=torch.empty_like(x,dtype=torch.int8)
    lo=torch.empty_like(hi)
    scale=torch.empty(t,device=x.device,dtype=torch.float32)
    _split[(t,)](x,hi,lo,scale,h,triton.next_power_of_2(h),num_warps=8 if h>1024 else 2)
    return hi.view(torch.int32),lo.view(torch.int32),scale



@triton.jit
def _dot4(x,w,a):
    return tl.inline_asm_elementwise(
        asm="dp4a.s32.s32 $0, $1, $2, $3;",
        constraints="=r,r,r,r",dtype=tl.int32,
        args=[x,w,a],is_pure=True,pack=1)


@triton.jit
def _gate(X, XL, XScale, W, Scale, Idx, Out, BLOCK:tl.constexpr):
    route=tl.program_id(1)
    expert=tl.load(Idx+route)
    row=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    k=tl.arange(0,256)
    a=tl.full((BLOCK,256),0,tl.int32)
    b=tl.full((BLOCK,256),0,tl.int32)
    ar=tl.full((BLOCK,256),0,tl.int32)
    br=tl.full((BLOCK,256),0,tl.int32)
    for j in tl.static_range(3):
        t=k+j*256
        x=tl.load(X+route//8*768+t)
        ptr=W+(expert*384+row[:,None])*768+t[None,:]
        xc=tl.broadcast_to(x[None,:],(BLOCK,256))
        xl=tl.load(XL+route//8*768+t)
        xr=tl.broadcast_to(xl[None,:],(BLOCK,256))
        w1=tl.load(ptr)
        w2=tl.load(ptr+192*768)
        a=_dot4(xc,w1,a)
        b=_dot4(xc,w2,b)
        ar=_dot4(xr,w1,ar)
        br=_dot4(xr,w2,br)
    xs=tl.load(XScale+route//8)
    sa=tl.load(Scale+expert*384+row)
    sb=tl.load(Scale+expert*384+192+row)
    gate=((tl.sum(a,1).to(tl.float32)+tl.sum(ar,1).to(tl.float32)/254.)*sa*xs).to(tl.bfloat16).to(tl.float32)
    up=((tl.sum(b,1).to(tl.float32)+tl.sum(br,1).to(tl.float32)/254.)*sb*xs).to(tl.bfloat16).to(tl.float32)
    act=(gate*tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32)
    tl.store(Out+route*192+row,act*up)


@triton.jit
def _down(X, XL, XScale, W, Scale, Idx, Mix, Out, BLOCK:tl.constexpr):
    tok=tl.program_id(1)
    row=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    off=tok*8+tl.arange(0,8)
    ids=tl.load(Idx+off)
    mix=tl.load(Mix+off)
    k=tl.arange(0,16)
    acc=tl.full((8,BLOCK,16),0,tl.int32)
    res=tl.full((8,BLOCK,16),0,tl.int32)
    for j in tl.static_range(3):
        t=k+j*16
        x=tl.load(X+off[:,None]*48+t[None,:])
        ptr=W+(ids[:,None,None]*3072+row[None,:,None])*48+t[None,None,:]
        xc=tl.broadcast_to(x[:,None,:],(8,BLOCK,16))
        xl=tl.load(XL+off[:,None]*48+t[None,:])
        xr=tl.broadcast_to(xl[:,None,:],(8,BLOCK,16))
        wt=tl.load(ptr)
        acc=_dot4(xc,wt,acc)
        res=_dot4(xr,wt,res)
    xs=tl.load(XScale+off)
    ws=tl.load(Scale+ids[:,None]*3072+row[None,:])
    z=((tl.sum(acc,2).to(tl.float32)+tl.sum(res,2).to(tl.float32)/254.)*ws*xs[:,None]).to(tl.bfloat16).to(tl.float32)
    tl.store(Out+tok*3072+row,tl.sum(z*mix[:,None],0))


def decode(x,fc,down,idx,mix,a=1,b=2,wa=1,wb=1,out=None,prepared=None,compact=None):
    batch=len(x)
    u,ul,s=split(x) if prepared is None else prepared
    fc,sf=fc
    down,sd=down
    temp=x.new_empty(batch*8,192)
    if out is None:
        out=torch.empty_like(x)
    _gate[(192//a,batch*8)](u,ul,s,fc.view(torch.int32),sf,idx,temp,a,num_warps=wa)
    v,vl,t=split(temp)
    if compact is not None:
        from starter.sixdown import downtile6
        return downtile6((v,vl,t),compact,idx,mix,out)
    _down[(3072//b,batch)](v,vl,t,down.view(torch.int32),sd,idx,mix,out,b,num_warps=wb)
    return out
