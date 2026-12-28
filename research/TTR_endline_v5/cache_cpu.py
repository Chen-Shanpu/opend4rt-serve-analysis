"""Cache per-video cross-attention K and V in eval mode, for CPU runs.
Uses original modules and weight tensors. One video per cache. Query blocks
are independent. Compare against the unmodified decoder before first use.
"""
import torch
from torch.nn import functional as F
class Decoder:
    def __init__(self,model,video,memory):
        self.model=model
        self.video=video
        self.states=[]
        assert not model.training
        for block in model.decoder.blocks:
            m=block.cross_attn
            assert m._qkv_same_embed_dim and not m.add_zero_attn and m.bias_k is None
            d=m.embed_dim
            kv=F.linear(block.norm_kv(memory),m.in_proj_weight[d:],m.in_proj_bias[d:])
            self.states.append(tuple(self.heads(t,m.num_heads).contiguous() for t in kv.chunk(2,-1)))
    @staticmethod
    def heads(t,h):return t.view(t.shape[0],t.shape[1],h,-1).transpose(1,2)
    def __call__(self,query):
        x=self.model.query_embedder(video=self.video,**query)
        for block,(k,v) in zip(self.model.decoder.blocks,self.states):
            m=block.cross_attn;d=m.embed_dim
            q=F.linear(block.norm_q(x),m.in_proj_weight[:d],m.in_proj_bias[:d])
            out=F.scaled_dot_product_attention(self.heads(q,m.num_heads),k,v,dropout_p=0.)
            x=x+m.out_proj(out.transpose(1,2).reshape_as(x))
            x=x+block.ff(block.norm_ff(x))
        return self.model.heads(self.model.decoder.out_norm(x))

