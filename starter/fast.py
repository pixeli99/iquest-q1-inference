"""Eight-GPU IQuest-Q1. Pre-fill uses grouped matmuls, decoding uses routed GEMV."""
import time

import torch
import torch.nn.functional as F
import torch.distributed as dist

from starter.model import rms_norm, Model
from starter import kernels


def pack(m):
    """Repack only the assigned TP shards, never serialize derived weights."""
    for layer in m.layers:
        if 'qkv' in layer:
            continue
        layer['qkv'] = torch.cat([layer[k] for k in ('q', 'k', 'v')])
        layer['q'], layer['k'], layer['v'] = layer['qkv'].split([768,128,128])
        if 'router' in layer:
            layer['fc'] = torch.cat([layer['gate'], layer['up']], dim=1)
            layer['gate'], layer['up'] = layer['fc'].chunk(2, dim=1)
        else:
            layer['fc'] = torch.cat([layer['gate'],layer['up']])
    return m


def tables(n, theta, device):
    inv = 1. / (theta ** (torch.arange(0,32,2,device=device).float()/32))
    pos = torch.arange(n,device=device).float()
    angles = pos[:,None] * inv
    a = torch.cat((angles,angles),dim=-1)[:,None]
    return a.cos().bfloat16(), a.sin().bfloat16()


def rotate(x, cs):
    c,s = cs
    r = x[:,:,:32]
    return torch.cat((r*c + torch.cat((-r[:,:,16:],r[:,:,:16]),-1)*s, x[:,:,32:]),dim=-1)


class Fast:
    def __init__(self,m,batch=2,limit=4096):
        assert m.world == 8 and m.kv_heads == 1
        self.m = pack(m)
        self.batch = batch
        self.limit = limit
        d = m.device
        self.device = d
        self.idx = torch.arange(limit+1,device=d)
        self.bounds = torch.arange(1,257,device=d)
        self.order = torch.arange(batch*limit*8,device=d)
        self.rows = torch.arange(batch,device=d)
        self.trig = [tables(limit+1,m.config[name],d) for name in ('rope_theta','swa_rope_theta')]
        self.window = [int(t=='sliding_attention') for t in m.types]
        self.kv = torch.empty((len(m.layers),2,batch,limit+1,128),device=d,dtype=m.dtype)
        for i,l in enumerate(m.layers):
            self.kv[i,0,:,0] = l['sink']
            self.kv[i,1,:,0].zero_()
        self.norm_eps = m.config['rms_norm_eps']
        self.decode_fn = kernels.expert_decode
        self.grouped_fn = kernels.expert_grouped

    def moe(self,x,l):
        if 'router' not in l:
            g,u = F.linear(x,l['fc']).chunk(2,-1)
            return F.linear(F.silu(g)*u,l['down'])
        scores = F.linear(x.float(),l['router'])
        v,idx = torch.topk(scores,8,dim=-1)
        coeff = v.softmax(-1)
        args = (x,l['fc'],l['down'],idx,coeff)
        if len(x)<=8:
            return self.decode_fn(*args)
        return self.grouped_fn(*args,self.bounds,self.order)

    def norm(self,x,w):
        return rms_norm(x,w,self.norm_eps)

    def layer(self,x,i,b,s,rot,pos,cap):
        m = self.m
        l = m.layers[i]
        h = self.norm(x,l['attention_norm'])
        qkv = F.linear(h,l['qkv']).view(-1,8,128)
        q = rotate(self.norm(qkv[:,:6],l['q_norm']),rot)
        k = rotate(self.norm(qkv[:,6:7],l['k_norm']),rot)
        v = qkv[:,7]
        ck,cv = self.kv[i,:,:b].unbind()
        if cap == 0:
            ck[:,1:s+1].copy_(k.view(b,s,128))
            cv[:,1:s+1].copy_(v.view(b,s,128))
            # The permanent zero-value sink occupies position 0. Pad one Q
            # row so the FlashAttention causal diagonal includes this slot.
            q0 = F.pad(q.view(b,s,6,128),(0,0,0,0,1,0)).transpose(1,2)
            k0 = ck[:,None,:s+1].expand(-1,6,-1,-1)
            v0 = cv[:,None,:s+1].expand(-1,6,-1,-1)
            out = F.scaled_dot_product_attention(q0,k0,v0,is_causal=True)
            attended = out.transpose(1,2)[:,1:].reshape(b*s,768)
        else:
            ck[self.rows[:b],pos+1] = k[:,0]
            cv[self.rows[:b],pos+1] = v
            mask = self.idx[None,:cap+1] > pos[:,None]+1
            score = torch.bmm(q.float(),ck[:,:cap+1].float().transpose(1,2)) * (128**-0.5)
            prob = score.masked_fill(mask[:,None,:],-torch.inf).softmax(-1)
            attended = torch.bmm(prob,cv[:,:cap+1].float()).bfloat16().reshape(b,768)
        a = m.reduce(F.linear(attended,l['o']))
        x = (x if i == 0 else h) + self.norm(a,l['attn_out_norm'])
        f = m.reduce(self.moe(self.norm(x,l['feed_forward_norm']),l))
        if i==0:
            return x+self.norm(f,l['ffn_out_norm'])
        return x+f*m.config['ffn_out_scale']

    def forward(self,tokens,pos,cap=0):
        # pos is the index of the last actual prompt token, or the position
        # of the current generated token. Padded suffixes cannot be attended.
        b,s = tokens.shape
        if cap:
            rot = [(c.index_select(0,pos),v.index_select(0,pos)) for c,v in self.trig]
        else:
            rot = [(c[:s].repeat(b,1,1),v[:s].repeat(b,1,1)) for c,v in self.trig]
        x = F.embedding(tokens.reshape(-1),self.m.embedding)
        for i in range(len(self.m.layers)):
            x = self.layer(x,i,b,s,rot[self.window[i]],pos,cap)
        if not cap:
            x = x.view(b,s,-1)[self.rows[:b],pos]
        x = self.norm(x,self.m.norm)
        return self.m.project(x)


class Graph:
    def __init__(self,fast,b,s,cap=0):
        device = fast.device
        self.ids = torch.zeros((b,s),dtype=torch.long,device=device)
        self.pos = torch.full((b,),s-1,dtype=torch.long,device=device)
        self.cap = cap
        self.graph = torch.cuda.CUDAGraph()
        for _ in range(2):
            fast.forward(self.ids,self.pos,cap)
        torch.cuda.synchronize()
        dist.barrier()
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            self.out = fast.forward(self.ids,self.pos,cap)
        self.graph.replay()
        torch.cuda.synchronize()
        dist.barrier()

    def __call__(self,tokens,pos):
        self.ids.copy_(tokens)
        self.pos.copy_(pos)
        self.graph.replay()
        return self.out
