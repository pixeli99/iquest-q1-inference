# Adapted from the official MTP verification loop for batched CUDA Graph replay.
"""Static GPU graphs for prefix processing and greedy speculation."""
import torch
import torch.distributed as dist


class Capture:
    def __init__(self,fn,*args):
        self.buffers=args
        self.graph=torch.cuda.CUDAGraph()
        for _ in range(2):
            fn(*args)
        torch.cuda.synchronize()
        dist.barrier()
        with torch.cuda.graph(self.graph,stream=torch.cuda.current_stream()):
            self.output=fn(*args)
        self.graph.replay()
        torch.cuda.synchronize()
        dist.barrier()

    def __call__(self,*args):
        for dst,src in zip(self.buffers,args):
            dst.copy_(src)
        self.graph.replay()
        return self.output


class Speculator:
    def __init__(self,target,draft):
        self.target,self.draft=target,draft
        self.dev=target.device
        self.prefills={}
        self.blocks={}

    def init(self,x,pos):
        b,s=x.shape
        h=self.target.prefill_hidden(x)
        self.draft.store(x[:,1:],h[:,:-1])
        previous=h[self.target.rows[:b],pos]
        logits=self.target.m.project(previous)
        return logits,previous

    def verify(self,cur,pos,prev,k,cap):
        # cur is a committed token not yet processed by the target.
        candidates=[cur]
        h=prev
        for j in range(k):
            t,h=self.draft.predict(candidates[-1],h,pos-1+j,cap)
            candidates.append(t)
        inputs=torch.stack(candidates,dim=1)
        verified=self.target.verify(inputs,pos,cap)
        b,s,d=verified.shape
        hidden=verified.view(b*s,d)
        if hasattr(self.target,"greedy"):
            choices=self.target.greedy(hidden).view(b,s)
        else:
            choices=self.target.m.project(hidden).argmax(-1).view(b,s)
        # Always correct the recursive draft entries with verified features.
        # Discarded positions are invisible under the next query's causal mask.
        self.draft.store(inputs[:,1:],verified[:,:-1],pos)
        matches=inputs[:,1:]==choices[:,:-1]
        number=matches.int().cumprod(-1).sum(-1)
        prior=verified[self.target.rows[:b],number]
        # Emit only target predictions, up to and including the first mismatch.
        response=torch.cat((number[:,None]+1,choices),dim=1)
        return response,prior

    def capture_prefill(self,b,s):
        self.prefills[b,s]=Capture(self.init,
            torch.zeros((b,s),device=self.dev,dtype=torch.long),
            torch.full((b,),s-1,device=self.dev,dtype=torch.long))

    def capture_block(self,b,cap,k):
        assert 1<=k<=self.draft.m.num_draft_slots
        run=lambda cur,pos,prev:self.verify(cur,pos,prev,k,cap)
        self.blocks[b,cap,k]=Capture(run,
            torch.zeros(b,device=self.dev,dtype=torch.long),
            torch.full((b,),1,device=self.dev,dtype=torch.long),
            torch.zeros((b,3072),device=self.dev,dtype=torch.bfloat16))
