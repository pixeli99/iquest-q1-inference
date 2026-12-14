"""Small-batch CUDA graph path; ordinary prefill remains available."""
import torch
import torch.nn.functional as F
from starter import fused, router
from starter.fast import Fast


class Turbo(Fast):
    def __init__(self,m,batch=2,limit=4096,reduce=None):
        super().__init__(m,batch,limit)
        self.reduce = reduce or m.reduce
        for l in m.layers:
            if 'router' in l and 'rw' not in l:
                l['rw'] = l['router'].bfloat16()

    def workspace(self,n):
        # Each reduction consumes its input on the same stream. A subsequent
        # producer can reuse the slot after the collective has completed.
        if getattr(self.reduce,"multicast",False) and n in self.reduce.slots:
            return self.reduce.slots[n][0]
        return None

    def linear_sum(self,x,w):
        out=self.workspace(len(x))
        if out is None:
            return self.reduce(F.linear(x,w))
        return self.reduce(torch.mm(x,w.t(),out=out))

    def moe(self,x,l):
        if len(x)<=8 and 'router' in l:
            idx,coeff = router.route(x,l['rw'])
            return self.decode_fn(x,l['fc'],l['down'],idx,coeff,out=self.workspace(len(x)))
        return super().moe(x,l)

    def forward(self,tokens,pos,cap=0):
        if not cap:
            return super().forward(tokens,pos)
        m = self.m
        b = tokens.shape[0]
        x = F.embedding(tokens.reshape(-1),m.embedding)
        h = self.norm(x,m.layers[0]["attention_norm"])
        for i,l in enumerate(m.layers):
            qkv = F.linear(h,l["qkv"])
            cos,sin = self.trig[self.window[i]]
            ck,cv = self.kv[i,:,:b].unbind()
            z = fused.attention(qkv,l,cos,sin,pos,ck,cv,cap,self.norm_eps)
            a = self.linear_sum(z,l["o"])
            r,n = fused.skip_norm(x if i==0 else h, a,l["attn_out_norm"],
                                  l["feed_forward_norm"],1.,self.norm_eps)
            f = self.reduce(self.moe(n,l))
            w = m.layers[i+1]["attention_norm"] if i+1<len(m.layers) else m.norm
            x,h = fused.skip_norm(r,f,l.get("ffn_out_norm"),w,
                                  m.config["ffn_out_scale"] if i else 1.,self.norm_eps)
        return m.project(h)
