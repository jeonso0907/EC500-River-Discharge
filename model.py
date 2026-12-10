"""One-way image-to-tabular information flow; no DINO inside trainable model."""
import torch
from torch import nn


class FeatureTokenizer(nn.Module):
    def __init__(self, n=8, dim=128):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n, dim) * .02)
        self.bias = nn.Parameter(torch.randn(n, dim) * .02)
        self.null = nn.Parameter(torch.zeros(1, 1, dim))

    def forward(self, x, observed):
        # x is standardized on train only; missing x is zero, never a target value.
        x = torch.where(observed, x, torch.zeros_like(x))
        f = x[..., None] * self.weight + self.bias
        f = f.masked_fill(~observed[..., None], 0)
        f = torch.cat((f, self.null.expand(len(x), -1, -1)), 1)
        # Null is always valid, including when all eight sensors are missing.
        mask = torch.cat((~observed, torch.zeros_like(observed[:, :1])), 1)
        return f, mask


class FeatureBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim*2), nn.GELU(), nn.Linear(dim*2, dim))

    def forward(self, f, mask, collect=False):
        z = self.norm(f)
        h, a = self.attn(z, z, z, key_padding_mask=mask, need_weights=collect, average_attn_weights=True)
        f = f + h
        f = (f + self.ff(f)).masked_fill(mask[..., None], 0)
        return f, a


def pool_features(f, mask):
    return f.masked_fill(mask[..., None], 0).sum(1) / (~mask).sum(1, keepdim=True).clamp_min(1)


def head(n):
    return nn.Sequential(nn.LayerNorm(n), nn.Linear(n, 256), nn.LayerNorm(256), nn.LeakyReLU(.01),
                         nn.Linear(256, 128), nn.LayerNorm(128), nn.LeakyReLU(.01), nn.Linear(128, 1))


class CrossRead(nn.Module):
    def __init__(self, vision_dim, dim, heads):
        super().__init__()
        self.patch = nn.Sequential(nn.LayerNorm(vision_dim), nn.Linear(vision_dim, dim))
        self.query_norm = nn.LayerNorm(dim)
        self.patch_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)

    def forward(self, f, p, mask, collect=False):
        p = self.patch_norm(self.patch(p))
        h, weights = self.attn(self.query_norm(f), p, p, need_weights=collect,
                               average_attn_weights=True)
        return (f+h).masked_fill(mask[..., None], 0), weights


class Sidecar(nn.Module):
    def __init__(self, dim=128, heads=4, n=8, vision_dim=768):
        super().__init__()
        self.tokenizer = FeatureTokenizer(n, dim)
        self.reads = nn.ModuleList(CrossRead(vision_dim, dim, heads) for _ in range(2))
        self.blocks = nn.ModuleList(FeatureBlock(dim, heads) for _ in range(2))
        self.head = head(dim)

    def forward(self, early, late, x, observed, collect=False):
        f, mask = self.tokenizer(x, observed)
        maps = {}
        for name, p, read, block in zip(('input','output'), (early,late), self.reads, self.blocks):
            f, cross = read(f, p, mask, collect)
            f, self_map = block(f, mask, collect)
            if collect:
                maps[name+'_cross'] = cross.masked_fill(mask[...,None], 0)
                maps[name+'_self'] = self_map.masked_fill(mask[...,None], 0)
        return self.head(pool_features(f,mask)).squeeze(-1), maps


def encoder_layers(backbone):
    for obj in (backbone, getattr(backbone,'model',None), getattr(backbone,'encoder',None)):
        if obj is not None and isinstance(getattr(obj,'layer',None), nn.ModuleList):
            return obj.layer
    raise RuntimeError('Unsupported HF DINOv3 encoder layout')


def read_patch_tokens(backbone, images):
    """Capture exact first block input; final last_hidden_state (post final norm)."""
    prefix = 1 + backbone.config.num_register_tokens
    captured = []
    def hook(module, args, kwargs):
        h = args[0] if args and torch.is_tensor(args[0]) else next((kwargs[k] for k in ('hidden_states','hidden_state') if k in kwargs), None)
        if h is None or h.ndim != 3: raise RuntimeError('Unexpected first-block input')
        captured.append(h[:,prefix:].detach().clone())
        # Return None: do not change DINO input.
    backbone.eval()
    handle = encoder_layers(backbone)[0].register_forward_pre_hook(hook, with_kwargs=True)
    try:
        with torch.inference_mode():
            final = backbone(pixel_values=images).last_hidden_state[:,prefix:]
    finally:
        handle.remove()
    expected = (len(images), (images.shape[-2]//16)*(images.shape[-1]//16), backbone.config.hidden_size)
    if len(captured)!=1 or captured[0].shape!=expected or final.shape!=expected:
        raise RuntimeError(f'Unexpected patch token shapes: {[x.shape for x in captured]}, {final.shape}, expected {expected}')
    return captured[0], final
