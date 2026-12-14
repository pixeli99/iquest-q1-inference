"""One causal target pass for proposed syntax and the first sign or digits."""
import torch
from starter.specgraph import Capture
import torch.distributed as dist


def compact_head(m,ids):
    # The grammar is identical for all requests. Retain exact FP32 head rows.
    index=ids-m.rank*m.head.size(0)
    own=(index>=0)&(index<m.head.size(0))
    weight=m.head.index_select(0,index.clamp(0,m.head.size(0)-1))
    weight.masked_fill_(~own[:,None],0.)
    if m.world>1:
        dist.all_reduce(weight)
    return weight


def consume(policy,preds,output,done):
    states=[policy.LINE]*len(output)
    for i,record in enumerate(preds):
        if done[i]:
            continue
        for t in record[1:1+record[0]]:
            output[i].append(t)
            state=states[i]
            states[i]=0 if state==policy.LINE else policy.advance(state,t)
    return states


class FinalPrefix:
    def __init__(self,t,policy):
        self.target=t
        self.ops={}
        self.masks=[policy.masks[s] for s in (policy.LINE,0,1,2,3)]
        stem=self.masks[1][1:2]
        assert len(stem)==1 and len(self.masks[0])==len(self.masks[2])==1
        self.masks[1]=stem
        self.proposed=torch.cat([self.masks[0],stem,self.masks[2],self.masks[3][:1]]).view(1,4)
        self.heads=compact_head(t.m,torch.cat(self.masks)).split([len(m) for m in self.masks])
        self.scale=t.m.config.get("logit_scale",1.)

    def predict(self,tok,pos,cap):
        b=len(pos)
        prefix=self.proposed.expand(b,4)
        # The four tokens are tentative. No row can emit a token past a
        # mismatch, and all five positions use masked target projections.
        seq=torch.cat((tok[:,None],prefix),1)
        h=self.target.verify(seq,pos,cap).float()
        picked=[]
        for i in range(5):
            scores=torch.nn.functional.linear(h[:,i],self.heads[i])*self.scale
            index=scores.argmax(-1)
            picked.append(self.masks[i].index_select(0,index))
        ids=torch.stack(picked,1)
        accepted=(prefix==ids[:,:-1]).int().cumprod(-1).sum(-1)+1
        # Conditional confidence at the fifth position. No probability is
        # emitted as text, and a syntax mismatch cannot pass an early check.
        ppm = torch.round(scores.softmax(-1).amax(-1) * 1_000_000).long()
        return torch.cat((accepted[:,None],ids,ppm[:,None]),1)

    def capture(self,b,cap):
        a=torch.zeros(b,device=self.target.device,dtype=torch.long)
        self.ops[b,cap]=Capture(lambda x,p:self.predict(x,p,cap),a,a+9)

    def choices(self,cur,pos,cap):
        return self.ops[len(cur),cap](cur,pos).tolist()
