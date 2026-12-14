"""Single- and double-row MoE routing with FP32 scores."""
import torch
import triton
import triton.language as tl
from starter.dp4 import _split


@triton.jit
def _router(X, W, Scores):
    e = tl.program_id(0)
    b = tl.program_id(1)
    c = tl.arange(0,1024)
    acc = tl.full((1024,),0.,tl.float32)
    for j in tl.static_range(3):
        d = c + j*1024
        x = tl.load(X + b*3072 + d).to(tl.float32)
        w = tl.load(W + e*3072 + d).to(tl.float32)
        acc += x*w
    tl.store(Scores+b*256+e,tl.sum(acc,0))


@triton.jit
def _rank(Scores, Id, Mix):
    b = tl.program_id(0)
    i = tl.arange(0,256)
    k = tl.arange(0,8)
    logits = tl.load(Scores+b*256+i)
    scores = tl.full((8,),0.,tl.float32)
    ids = tl.full((8,),0,tl.int32)
    # For finite logits this bit transform preserves float ordering in
    # signed int32. Each warp can reduce values and break ties independently.
    z = tl.where(logits == 0., 0., logits).to(tl.int32,bitcast=True)
    vals = z ^ tl.where(z < 0, 0x7fffffff, 0)
    for j in tl.static_range(8):
        v = tl.max(vals,0)
        index = tl.min(tl.where(vals == v,i,256),0)
        value = (v ^ tl.where(v < 0,0x7fffffff,0)).to(tl.float32,bitcast=True)
        ids = tl.where(k==j,index,ids)
        scores = tl.where(k==j,value,scores)
        vals = tl.where(i==index,-2147483647,vals)
    probs = tl.exp(scores - tl.max(scores,0))
    tl.store(Id+b*8+k,ids)
    tl.store(Mix+b*8+k,probs/tl.sum(probs,0))


def route(x,w):
    b = len(x)
    scores = torch.empty((b,256),device=x.device,dtype=torch.float32)
    idx = torch.empty((b,8),device=x.device,dtype=torch.int32)
    weights = torch.empty((b,8),device=x.device,dtype=torch.float32)
    _router[(256,b)](x,w,scores,num_warps=4)
    _rank[(b,)](scores,idx,weights,num_warps=1)
    return idx,weights


@triton.jit
def _choose_and_split(X, Scores, Id, Mix, Hi, Lo, Scale):
    # Each token has two independent blocks. Both use program_id(0)
    # as the row, and neither consumes data produced by the other.
    if tl.program_id(1)==0:
        _rank(Scores,Id,Mix)
    else:
        _split(X,Hi,Lo,Scale,3072,4096)


def prepare(x,w):
    b=len(x)
    assert x.is_contiguous() and x.size(1)==3072
    scores=x.new_empty((b,256),dtype=torch.float32)
    idx=x.new_empty((b,8),dtype=torch.int32)
    weights=x.new_empty((b,8),dtype=torch.float32)
    hi=torch.empty_like(x,dtype=torch.int8)
    lo=torch.empty_like(hi)
    scale=x.new_empty((b,),dtype=torch.float32)
    _router[(256,b)](x,w,scores,num_warps=4)
    _choose_and_split[(b,2)](x,scores,idx,weights,hi,lo,scale,num_warps=2)
    return idx,weights,(hi.view(torch.int32),lo.view(torch.int32),scale)
