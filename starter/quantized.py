"""In-memory expert weights for block verification and short prefills."""
import torch
import torch.nn.functional as F
from starter import dp4, w8, router, tiled, blockattn, fused, sixdown
from starter.specmodel import BlockTarget
from starter import sixgate


class ByteTarget(BlockTarget):
    byte_layers=()

    def quantize(self):
        torch.cuda.empty_cache()
        for i,layer in enumerate(self.m.layers):
            if "router" in layer:
                layer["gate_bits"]=8 if i in self.byte_layers else 6
                encode=sixgate.pack if layer["gate_bits"]==6 else w8.quantize
                layer["fq"]=encode(layer["fc"])
                layer["dq"]=w8.quantize(layer["down"])
                layer["six"]=sixdown.pack(layer["down"])

    def prefill_hidden(self,tokens):
        if tokens.numel()>512:
            return super().prefill_hidden(tokens)
        m=self.m
        b,s=tokens.shape
        p=self.idx[:s].repeat(b)
        x=F.embedding(tokens.reshape(-1),m.embedding)
        h=self.norm(x,m.layers[0]["attention_norm"])
        for i,l in enumerate(m.layers):
            qkv=F.linear(h,l["qkv"])
            cos,sin=self.trig[self.window[i]]
            ck,cv=self.kv[i,:,:b].unbind()
            q=qkv.new_empty((b*s,6,128))
            blockattn._qk_append[(b*s*7,)](
                qkv,l["q_norm"],l["k_norm"],cos,sin,p,q,ck,cv,
                ck.stride(0)//128,self.norm_eps,s,num_warps=1)
            q0=F.pad(q.view(b,s,6,128),(0,0,0,0,1,0)).transpose(1,2)
            k0=ck[:,None,:s+1].expand(-1,6,-1,-1)
            v0=cv[:,None,:s+1].expand(-1,6,-1,-1)
            att=F.scaled_dot_product_attention(q0,k0,v0,is_causal=True)
            attended=att.transpose(1,2)[:,1:].reshape(b*s,768)
            a=m.reduce(F.linear(attended,l["o"]))
            r,n=fused.skip_norm(x if i==0 else h,a,l["attn_out_norm"],
                                l["feed_forward_norm"],1.,self.norm_eps)
            f=m.reduce(self.moe(n,l))
            w=m.layers[i+1]["attention_norm"] if i+1<len(m.layers) else m.norm
            x,h=fused.skip_norm(r,f,l.get("ffn_out_norm"),w,
                                m.config["ffn_out_scale"] if i else 1.,self.norm_eps)
        return h.view(b,s,-1)

    def moe(self,x,l,out=None):
        if len(x) in (64,128,256,512) and "fq" in l:
            scores=F.linear(x.float(),l["router"])
            values,idx=scores.topk(8)
            return tiled.tiled_moe(x,l,idx,values.softmax(-1),self)
        if 2<len(x)<=10 and "fq" in l:
            if out is None:
                out=self.workspace(len(x))
            idx,weight,q=router.prepare(x,l["rw"])
            if l["gate_bits"]==6:
                tmp=x.new_empty((len(x)*8,192))
                sixgate.project(q,l["fq"],idx,tmp)
                if out is None:
                    out=torch.empty_like(x)
                return sixdown.downtile6(dp4.split(tmp),l["six"],idx,weight,out)
            return dp4.decode(x,l["fq"],l["dq"],idx,weight,
                              out=out,prepared=q,compact=l["six"])
        return super().moe(x,l)
