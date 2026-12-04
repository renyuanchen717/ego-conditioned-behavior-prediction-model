"""Inference-only sparse graph attention using the loaded NDPNet weights."""
from types import MethodType

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _aggregate(Q, KV, R, ORDER, SRC, OFFSETS, OUT,
               H: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr,
               REL: tl.constexpr, B: tl.constexpr):
    dst = tl.program_id(0)
    head = tl.program_id(1)
    dim = tl.arange(0, D)
    lanes = tl.arange(0, B)
    begin = tl.load(OFFSETS + dst)
    end = tl.load(OFFSETS + dst + 1)
    q = tl.load(Q + (dst * H + head) * D + dim)
    maximum = -float("inf")
    norm = 0.
    weighted = tl.full((D,), 0, tl.float32)
    for start in range(begin, end, B):
        active = start + lanes < end
        edge = tl.load(ORDER + start + lanes, mask=active, other=0)
        src = tl.load(SRC + edge, mask=active, other=0)
        idx = (src[:, None] * 2 * H + head) * D + dim[None, :]
        k = tl.load(KV + idx, mask=active[:, None], other=0.)
        v = tl.load(KV + H*D + idx, mask=active[:, None], other=0.)
        if REL:
            ri = (edge[:, None] * 2 * H + head) * D + dim[None, :]
            k += tl.load(R + ri, mask=active[:, None], other=0.)
            v += tl.load(R + H*D + ri, mask=active[:, None], other=0.)
        scores = tl.where(active, tl.sum(q[None, :] * k, axis=1) * SCALE, -float("inf"))
        newmax = tl.maximum(maximum, tl.max(scores, axis=0))
        decay = tl.exp(maximum-newmax)
        weights = tl.exp(scores-newmax)
        weighted = decay*weighted + tl.sum(weights[:, None]*v, axis=0)
        norm = norm*decay + tl.sum(weights, axis=0)
        maximum = newmax
    tl.store(OUT + (dst*H+head)*D + dim, weighted / tl.maximum(norm, 1.e-12))


def _block(self, x_src, x_dst, r, edge_index):
    q = self.to_q(x_dst).contiguous()
    kv = F.linear(x_src, self.kv_weight, self.kv_bias)
    has_relative = self.has_pos_emb and r is not None
    rel = F.linear(r, self.krvr_weight, self.krvr_bias) if has_relative else kv
    src, dst = edge_index
    order = torch.argsort(dst, stable=True)
    offsets = torch.searchsorted(dst[order], torch.arange(len(q)+1, device=q.device))
    out = torch.empty_like(q)
    if len(q):
        _aggregate[(len(q),self.num_heads)](q,kv,rel,order,src.contiguous(),offsets,out,
            self.num_heads,self.head_dim,self.scale,has_relative,16)
    return self.to_out(self.update(out,x_dst))


def _pack(layer, key, value, stem):
    layer.register_buffer(stem+'_weight',torch.cat([key.weight,value.weight]).detach(),persistent=False)
    layer.register_buffer(stem+'_bias',torch.cat([torch.zeros_like(value.bias),value.bias]).detach(),persistent=False)


def install(model):
    count=0
    for layer in model.modules():
        if type(layer).__name__!='AttentionLayer':
            continue
        if layer.head_dim & (layer.head_dim-1):
            raise ValueError('Unsupported head dimension')
        _pack(layer,layer.to_k,layer.to_v,'kv')
        if layer.has_pos_emb:
            _pack(layer,layer.to_k_r,layer.to_v_r,'krvr')
        layer._attn_block=MethodType(_block,layer)
        count+=1
    if not count:
        raise ValueError('No native attention layer found')
    return count
