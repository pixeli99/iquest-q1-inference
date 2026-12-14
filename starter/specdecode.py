# Adapted from the official speculative decoder with per-row budgets and stopping.
"""Use the target's greedy predictions for the scratch section, then its grammar."""
import torch


class SpecDecode:
    def __init__(self,decoder,spec,k=3,blocks=52):
        self.decoder=decoder
        self.spec=spec
        self.k=k
        self.dev=decoder.device
        self.max_blocks=blocks

    def batch(self,inputs,limits,policy):
        from starter.format import IntegerFormat
        dec=self.decoder
        b=len(inputs)
        lengths=[len(x) for x in inputs]
        prepare,s=dec.pick(self.spec.prefills,b,max(lengths))
        step,cap=dec.pick(dec.step,b,max(lengths)+max(limits)+self.k)
        verify=self.spec.blocks[b,cap,self.k]
        x=torch.tensor([seq+[0]*(s-l) for seq,l in zip(inputs,lengths)],device=self.dev)
        pos=torch.tensor(lengths,device=self.dev)-1
        logits,h=prepare(x,pos)
        first=policy.sample(logits,[policy.OPEN]*b)
        output=[[t] for t in first]
        budget=[min(policy.steps,n-10) for n in limits]
        active=[True]*b
        done=[False]*b

        def pending():
            cur=[row[-1] for row in output]
            off=[l+len(row)-1 for l,row in zip(lengths,output)]
            return torch.tensor([cur,off],device=self.dev,dtype=torch.long).unbind()

        # The two rows can accept different numbers of tokens per block.
        # Cap verification work for the pair, independent of its contents.
        single=getattr(self.spec,'single',{})
        for _ in range(self.max_blocks):
            if not any(active):
                break
            cur,pos=pending()
            if b==2 and not all(active) and single:
                i=0 if active[0] else 1
                hidden=h[i:i+1] if len(h)>1 else h
                predictions,h=single[i,cap,self.k](cur[i:i+1],pos[i:i+1],hidden)
                results=((i,predictions[0].tolist()),)
            else:
                predictions,h=verify(cur,pos,h)
                results=enumerate(predictions.tolist())
            for i,values in results:
                if not active[i]:
                    continue
                row=output[i]
                for t in values[1:1+values[0]]:
                    if t==0:
                        done[i]=True
                        active[i]=False
                        break
                    row.append(t)
                    if t in policy.brace and policy.boxed.search(
                            policy.tokenizer.decode(row,skip_special_tokens=False)):
                        done[i]=True
                    if done[i] or len(row)>=budget[i] or (policy.early and t==policy.think_end):
                        active[i]=False
                        break
        states=[policy.LINE]*b
        while not all(done):
            cur,pos=pending()
            z=step(cur.view(b,1),pos)
            masks=[IntegerFormat.within_budget(st,n-len(row))
                   for st,n,row in zip(states,limits,output)]
            picks=policy.sample(z,masks)
            for i,t in enumerate(picks):
                if done[i]:
                    continue
                output[i].append(t)
                states[i]=0 if states[i]==policy.LINE else policy.advance(states[i],t)
                if states[i]<0 or len(output[i])>=limits[i]:
                    done[i]=True
                    states[i]=0
        return [policy.tokenizer.decode(row,skip_special_tokens=False) for row in output]
