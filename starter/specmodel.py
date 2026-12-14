# Adapted from the official MTP pairing algorithm for tensor-parallel verification.
"""Speculative verifier and the optional recursive MTP supplied with IQuest-Q1.

Pairing and rollback are based on the official starter/mtp_engine.py; see NOTICE.
The accepted prefix is always determined by the target, never by the draft.
"""
import torch
import torch.nn.functional as F
import torch.distributed as dist

from starter import blockattn, fused, projection, sliceq
from starter.fast import rotate
from starter.turbo import Turbo


class BlockTarget(Turbo):
    alternating=None

    def merge(self,slots,kind,x,z,proj,weight,scale):
        if slots is None:
            return fused.skip_norm(x,self.reduce(z),proj,weight,scale,self.norm_eps)
        return slots.skip(kind,x,z,proj,weight,scale,self.norm_eps)

    def prefill_hidden(self,tokens):
        b,s=tokens.shape
        rot=[(c[:s].repeat(b,1,1),v[:s].repeat(b,1,1)) for c,v in self.trig]
        x=F.embedding(tokens.reshape(-1),self.m.embedding)
        for i in range(len(self.m.layers)):
            x=self.layer(x,i,b,s,rot[self.window[i]],None,0)
        return self.norm(x,self.m.norm).view(b,s,-1)

    def verify(self,tokens,pos,cap):
        m=self.m
        b,s=tokens.shape
        slots=self.alternating if b*s in (4,8) else None
        p=(pos[:,None]+self.idx[:s]).reshape(-1)
        x=F.embedding(tokens.reshape(-1),m.embedding)
        h=self.norm(x,m.layers[0]["attention_norm"])
        for i,l in enumerate(m.layers):
            qkv=projection.qkv(h,l["qkv"])
            cos,sin=self.trig[self.window[i]]
            ck,cv=self.kv[i,:,:b].unbind()
            attended=sliceq.attention(qkv,l,cos,sin,p,ck,cv,cap,self.norm_eps,s)
            buf=slots.work(b*s,0) if slots else self.workspace(b*s)
            a=projection.output(attended,l["o"],buf)
            r,n=self.merge(slots,0,x if i==0 else h,a,l["attn_out_norm"],
                           l["feed_forward_norm"],1.)
            f=self.moe(n,l,slots.work(b*s,1)) if slots else self.moe(n,l)
            w=m.layers[i+1]["attention_norm"] if i+1<len(m.layers) else m.norm
            x,h=self.merge(slots,1,r,f,l.get("ffn_out_norm"),w,
                           m.config["ffn_out_scale"] if i else 1.)
        return h.view(b,s,-1)


class Recursive(Turbo):
    def combine(self,ids,prev):
        # The first half of ranks projects the embedding and the rest projects
        # its paired target feature. Only the local 768 input columns are read.
        m=self.m
        if m.rank < 4:
            x=self.norm(F.embedding(ids,m.embedding),m.enorm)
        else:
            x=self.norm(prev,m.hnorm)
        w=m.eh_proj.size(1)
        i=m.rank%4*w
        return self.linear_sum(x[:,i:i+w],m.eh_proj)

    def store(self,ids,prev,start=None):
        # Materialize teacher-forced K/V. The single released draft layer's
        # K/V depend solely on this position's pair, not on prior attention.
        b,s=ids.shape
        l=self.m.layers[0]
        hidden=self.combine(ids.reshape(-1),prev.reshape(b*s,3072))
        h=self.norm(hidden,l["attention_norm"])
        kv=F.linear(h,l["qkv"][768:]).view(-1,2,128)
        cos,sin=self.trig[1]
        ck,cv=self.kv[0,:,:b].unbind()
        if start is None:
            rot=(cos[:s].repeat(b,1,1),sin[:s].repeat(b,1,1))
        else:
            p=(start[:,None]+self.idx[:s]).flatten()
            rot=(cos.index_select(0,p),sin.index_select(0,p))
        k=rotate(self.norm(kv[:,:1],l["k_norm"]),rot).view(b,s,128)
        v=kv[:,1].view(b,s,128)
        if start is None:
            ck[:,1:s+1].copy_(k)
            cv[:,1:s+1].copy_(v)
        else:
            rows=self.rows[:b,None]
            col=p.view(b,s)+1
            ck[rows,col]=k
            cv[rows,col]=v

    def predict(self,ids,prev,pos,cap):
        m=self.m
        l=m.layers[0]
        x=self.combine(ids,prev)
        qkv=F.linear(self.norm(x,l["attention_norm"]),l["qkv"])
        cos,sin=self.trig[1]
        ck,cv=self.kv[0,:,:len(ids)].unbind()
        attn=blockattn.attention(qkv,l,cos,sin,pos,ck,cv,cap,self.norm_eps,
                                 window=m.config["sliding_window"])
        a=self.linear_sum(attn,l["o"])
        x=x.float()+self.norm(a,l["attn_out_norm"])
        f=self.reduce(self.moe(self.norm(x,l["feed_forward_norm"]).bfloat16(),l))
        x=x+self.norm(f,l["ffn_out_norm"])
        h=self.norm(x,m.norm).bfloat16()
        choice=self.greedy(h) if hasattr(self,"greedy") else m.project(h).argmax(-1)
        return choice,h
