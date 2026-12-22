import math

import torch
from torch import nn
from torch.nn import functional as F

from cyberyuri.motion import COND_DIM, MOTION_DIM, PREFIX, WIN


def rope(q, cos, sin):
    a, b = q.chunk(2, -1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


class Layer(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d, elementwise_affine=False), nn.LayerNorm(d, elementwise_affine=False)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.bias = nn.Parameter(torch.zeros(6, d))

    def forward(self, x, mod, cos, sin):
        s1, k1, g1, s2, k2, g2 = (mod + self.bias)[:, :, None].unbind(1)
        B, T, D = x.shape
        h = self.n1(x) * (1 + k1) + s1
        q, k, v = self.qkv(h).view(B, T, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(rope(q, cos, sin), rope(k, cos, sin), v)
        x = x + (1 + g1) * self.out(h.transpose(1, 2).reshape(B, T, D))
        return x + (1 + g2) * self.ff(self.n2(x) * (1 + k2) + s2)


CALM = (0.008, 0.03, 0.03, 0.008, 0.016, 0.016, 0.008, 0.016, 0.016)


def join(x, prefix, std):
    new, there = x[:, PREFIX:], x[:, PREFIX - 1:PREFIX]
    k = torch.arange(1, new.shape[1] + 1, device=x.device, dtype=x.dtype)[None, :, None]
    with torch.no_grad():
        jolt = lambda y: ((y[:, 2:] - 2 * y[:, 1:-1] + y[:, :-2]) * std).unflatten(-1, (9, 3)).square().sum(-1)
        calm = x.new_tensor(CALM) ** 2
        part = (calm / (calm + torch.cat([jolt(prefix[:, -6:]), jolt(new[:, :6])], 1).mean(1, keepdim=True))).repeat_interleave(3, -1)
    step = part * (new[:, 1:2] - new[:, :1]) + (1 - part) * (new[:, :1] - there)
    off, speed = prefix[:, -1:] - (new[:, :1] - step), (prefix[:, -1:] - prefix[:, -2:-1] - step) * part
    slow = torch.cat([x.new_full((9,), 12.0), x.new_full((18,), 5.0)])
    return torch.cat([prefix, new + (off + (speed + off / slow) * k) * torch.exp(-k / slow)], 1)


class FlowModel(nn.Module):
    def __init__(self, d=512, layers=6, heads=8):
        super().__init__()
        self.inp = nn.Linear(MOTION_DIM + 1, d)
        self.cond = nn.Sequential(nn.Linear(COND_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.time = nn.Sequential(nn.Linear(128, 256), nn.SiLU(), nn.Linear(256, 6 * d))
        self.layers = nn.ModuleList(Layer(d, heads) for _ in range(layers))
        self.norm, self.out = nn.LayerNorm(d), nn.Linear(d, MOTION_DIM)
        for l in self.layers:
            nn.init.zeros_(l.out.weight)
            nn.init.zeros_(l.ff[2].weight)
        nn.init.zeros_(self.time[2].weight)
        nn.init.zeros_(self.out.weight)
        ang = torch.arange(WIN)[:, None] / 1000 ** (torch.arange(d // heads // 2) / (d // heads // 2))
        self.register_buffer("cos", ang.cos(), persistent=False)
        self.register_buffer("sin", ang.sin(), persistent=False)
        self.register_buffer("mean", torch.zeros(MOTION_DIM))
        self.register_buffer("std", torch.ones(MOTION_DIM))

    def forward(self, x, known, t, cond):
        f = t[:, None] * 1000 * torch.exp(-math.log(1e4) * torch.arange(64, device=t.device) / 64)
        mod = self.time(torch.cat([f.cos(), f.sin()], -1)).view(len(x), 6, -1)
        h = self.inp(torch.cat([x, known[..., None]], -1)) + self.cond(cond)
        T = x.shape[1]
        for l in self.layers:
            h = l(h, mod, self.cos[:T], self.sin[:T])
        return self.out(self.norm(h))

    @torch.no_grad()
    def window(self, cond, prefix=None, steps=10, temperature=1.0, gen=None):
        B, T, _ = cond.shape
        x = torch.randn(B, T, MOTION_DIM, device=cond.device, generator=gen) * temperature
        known = torch.zeros(B, T, device=cond.device)
        if prefix is not None:
            known[:, :PREFIX] = 1
        for i in range(steps):
            t = i / steps
            if prefix is not None:
                x[:, :PREFIX] = prefix
            with torch.autocast(cond.device.type, dtype=torch.bfloat16):
                clean = self(x, known, torch.full((B,), t, device=cond.device), cond).float()
            if prefix is not None and i == steps - 1:
                clean = join(clean, prefix, self.std)
            x = x + (clean - x) / (1 - t) / steps
        return x

    @torch.no_grad()
    def generate(self, cond, steps=10, temperature=1.0, seed=0):
        B, T, C = cond.shape
        gen = torch.Generator(cond.device).manual_seed(seed)
        hop = WIN - PREFIX
        n = max(0, -(-(T - WIN) // hop))
        cond = torch.cat([cond, cond[:, -1:].expand(B, WIN + n * hop - T, C)], 1)
        if torch.is_tensor(temperature):
            temperature = temperature.to(cond.device)
            temperature = torch.cat([temperature, temperature[:, -1:].expand(-1, WIN + n * hop - T, -1)], 1)
        part = lambda a, b: temperature[:, a:b] if torch.is_tensor(temperature) else temperature
        out = self.window(cond[:, :WIN], None, steps, part(0, WIN), gen)
        for k in range(1, n + 1):
            w = self.window(cond[:, k * hop:k * hop + WIN], out[:, -PREFIX:], steps, part(k * hop, k * hop + WIN), gen)
            out = torch.cat([out, w[:, PREFIX:]], 1)
        return (out * self.std + self.mean)[:, :T]


def load_model(path, device):
    model = FlowModel().to(device).eval()
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True)["ema"])
    return model


def count(model):
    return sum(p.numel() for p in model.parameters())
