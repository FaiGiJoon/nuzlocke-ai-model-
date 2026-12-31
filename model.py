"""Een kleine transformer in de stijl van Llama, helemaal zelf geschreven.

Dezelfde bouwstenen als Llama en Qwen: RMSNorm, RoPE, SwiGLU en causale attention.
Alleen het formaat is kleiner.
"""
from dataclasses import dataclass, asdict
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab: int = 4096
    dim: int = 256        # breedte van elke token-vector
    lagen: int = 4        # aantal transformer-blokken
    heads: int = 4        # aantal attention-heads
    ffn: int = 704        # breedte van het feed-forward-deel
    ctx: int = 256        # maximale lengte in tokens
    rope: float = 10000.0
    eps: float = 1e-5

    dict = asdict


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rope_tabel(c):
    d = c.dim // c.heads
    freq = 1.0 / c.rope ** (torch.arange(0, d, 2).float() / d)
    hoek = torch.outer(torch.arange(c.ctx).float(), freq)
    return hoek.cos(), hoek.sin()


def draai(x, cos, sin):
    """RoPE: geeft posities door door paren getallen te roteren."""
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)


class Blok(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.attn_norm = RMSNorm(c.dim, c.eps)
        self.q = nn.Linear(c.dim, c.dim, bias=False)
        self.k = nn.Linear(c.dim, c.dim, bias=False)
        self.v = nn.Linear(c.dim, c.dim, bias=False)
        self.o = nn.Linear(c.dim, c.dim, bias=False)
        self.ffn_norm = RMSNorm(c.dim, c.eps)
        self.gate = nn.Linear(c.dim, c.ffn, bias=False)
        self.up = nn.Linear(c.dim, c.ffn, bias=False)
        self.down = nn.Linear(c.ffn, c.dim, bias=False)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        h = self.attn_norm(x)
        vorm = lambda t: t.view(B, T, self.c.heads, -1).transpose(1, 2)
        q, k, v = vorm(self.q(h)), vorm(self.k(h)), vorm(self.v(h))
        q, k = draai(q, cos, sin), draai(k, cos, sin)
        h = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(h.transpose(1, 2).reshape(B, T, C))
        h = self.ffn_norm(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class MiniLLM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.dim)   # ook gebruikt als uitvoerlaag
        self.blokken = nn.ModuleList(Blok(c) for _ in range(c.lagen))
        self.norm = RMSNorm(c.dim, c.eps)
        cos, sin = rope_tabel(c)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        for n, p in self.named_parameters():
            if p.dim() == 2:
                std = 0.02 / (2 * c.lagen) ** 0.5 if n.endswith(("o.weight", "down.weight")) else 0.02
                nn.init.normal_(p, 0, std)

    def forward(self, idx, doel=None):
        T = idx.shape[1]
        x = self.emb(idx)
        for b in self.blokken:
            x = b(x, self.cos[:T], self.sin[:T])
        x = self.norm(x)
        if doel is None:
            return F.linear(x, self.emb.weight)
        m = doel != -100                            # alleen het antwoord telt mee
        return F.cross_entropy(F.linear(x[m], self.emb.weight), doel[m])

    @torch.no_grad()
    def antwoord(self, reeksen, stop, max_nieuw=90):
        """Greedy genereren voor een batch prompts van verschillende lengte."""
        dev = self.emb.weight.device
        lens = torch.tensor([len(r) for r in reeksen], device=dev)
        buf = torch.full((len(reeksen), min(self.c.ctx, int(lens.max()) + max_nieuw)), stop, device=dev)
        for i, r in enumerate(reeksen):
            buf[i, :len(r)] = torch.tensor(r, device=dev)
        begin, klaar = lens.clone(), torch.zeros(len(reeksen), dtype=torch.bool, device=dev)
        rij = torch.arange(len(reeksen), device=dev)
        while not klaar.all() and int(lens.max()) < buf.shape[1]:
            t = self(buf[:, :int(lens.max())])[rij, lens - 1].argmax(-1)
            t = torch.where(klaar, torch.full_like(t, stop), t)
            buf[rij, lens] = t
            klaar |= t == stop
            lens = lens + (~klaar).long()
        return [buf[i, begin[i]:lens[i]].tolist() for i in range(len(reeksen))]
