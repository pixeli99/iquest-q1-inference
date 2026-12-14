"""Eight-rank H200 reduction via PyTorch's CUDA symmetric memory operator."""
import torch
import torch.distributed as dist


class SmallReduce:
    def __init__(self, device, batches=(1,2)):
        import torch.distributed._symmetric_memory as sym
        self.name = dist.group.WORLD.group_name
        self.slots = {}
        for b in batches:
            buf = sym.empty((b,3072),dtype=torch.bfloat16,device=device)
            shared = sym.rendezvous(buf,group=dist.group.WORLD)
            self.slots[b]=(buf,shared)
        # Agree across all ranks before capturing a graph. Without NVLink
        # multicast, retain the CUDA symmetric-memory copy/reduce operation.
        supported = (hasattr(torch.ops.symm_mem,"multimem_one_shot_all_reduce")
                     and all(isinstance(getattr(h,"multicast_ptr",None),int)
                             and h.multicast_ptr != 0 for _,h in self.slots.values()))
        flag = torch.tensor(int(supported),device=device,dtype=torch.int32)
        dist.all_reduce(flag,op=dist.ReduceOp.MIN)
        self.multicast = bool(flag.item())

    def __call__(self,x):
        if x.size(0) in self.slots:
            buf,_ = self.slots[x.size(0)]
            if self.multicast:
                if x is not buf:
                    buf.copy_(x)
                return torch.ops.symm_mem.multimem_one_shot_all_reduce(buf,"sum",self.name)
            return torch.ops.symm_mem.one_shot_all_reduce_copy(buf,x,"sum",self.name)
        dist.all_reduce(x)
        return x
