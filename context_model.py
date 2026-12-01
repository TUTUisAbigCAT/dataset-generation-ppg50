"""Cross-attention to the neighbouring 30-s windows (t-1 and t+1) for the ppg_training generator.

Opt-in with config["context"]["enabled"]. The current window t goes through the SSSD-S4 imputer as
before (1500 samples, every sample is a query). Each neighbour window (its PPG, stage one-hot and event
flags) has its own encoder: a 1x1 convolution and `encoder_layers` S4 layers at the full 50 Hz
resolution, then non-overlapping patches of `patch_samples` samples become tokens. In every residual
block, between the two S4 layers (where the classic SSSD block adds its condition), the current window
attends to the tokens of both neighbours:

    h <- h + W_out Attention(Q from h, K and V from the tokens of t-1 and t+1)

W_out (and its bias) starts at zero, so a new model computes exactly the base model and an existing
best.pt can be loaded into it (the base parameters keep their names; the new ones start with
CONTEXT_PREFIXES). A zero output projection, unlike a zero scalar gate, gets a useful gradient from the
first step (the attention output times the loss gradient), so the context path starts learning at once.

Positions are times in seconds on one axis whose origin is the start of window t:
    tokens of t-1      -30 + (j + 0.5) * patch / 50      (patch 25: -29.75, -29.25, ..., -0.25)
    samples of t       n / 50                             (0, 0.02, ..., 29.98)
    tokens of t+1      +30 + (j + 0.5) * patch / 50      (patch 25: 30.25, ..., 59.75)
RoPE rotates Q and K by these times, so every attention score depends only on t_q - t_k, with its sign
(positive: the past window, negative: the next one). V is not rotated. Separate encoders for t-1 and
t+1 already give each side its own learned offset (the patch bias), which is what a type embedding adds.

A missing neighbour (night edge, gap in the recording, unusable epoch, or dropped during training) is
masked out; with both missing the attention adds nothing and the output is the base model's.

attention = "self" (config context.attention): in every block the sequence [t-1 tokens, the 1500 samples of
t, t+1 tokens] goes through one self-attention and only the outputs at t's samples are kept (those at the
neighbour tokens are discarded). Because the neighbours' outputs are thrown away, this is computed exactly as
attention with queries from t and keys / values from the whole sequence (the same q, k, v projections for
every element; RoPE on the same seconds axis). Compared with "cross", t also attends to its own samples, in
one softmax with the neighbours; with both neighbours missing it is self-attention within t.

The upstream code (TSImputers, utils) is used unchanged: the residual block's forward is repeated here
with the attention inserted.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from TSImputers.S4Model import S4Layer
from TSImputers.SSSDS4Imputer import SSSDS4Imputer, swish
from utils.util import calc_diffusion_step_embedding

FS = 50.0
CONTEXT_PREFIXES = ("context_prev.", "context_next.", "cross_attention.")


# --------------------------------------------------------------------------- time axis and RoPE
def query_times(samples, fs=FS):
    """Time (s) of every sample of the current window."""
    return torch.arange(samples, dtype=torch.float64) / fs


def token_times(samples, patch, side, fs=FS):
    """Centre time (s) of every token of the previous (side -1) or next (side +1) window."""
    centres = (torch.arange(samples // patch, dtype=torch.float64) + 0.5) * patch / fs
    return centres + side * samples / fs


def rope_periods(head_dim, min_period_s, max_period_s):
    """head_dim / 2 rotation periods (s), log-spaced from min to max."""
    return torch.logspace(math.log10(min_period_s), math.log10(max_period_s), head_dim // 2, dtype=torch.float64)


def rope_angles(times, periods):
    """(cos, sin) [N, head_dim / 2] of the angles 2 pi t / period, computed in float64."""
    angle = times[:, None] * (2.0 * math.pi / periods)[None, :]
    return angle.cos(), angle.sin()


def rotate(x, cos, sin):
    """Rotate the feature pairs (0, 1), (2, 3), ... of x [..., N, head_dim] by the given angles."""
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


# --------------------------------------------------------------------------- modules
class ContextEncoder(nn.Module):
    """One neighbour window [B, L, C] -> tokens [B, L / patch, dim]."""

    def __init__(self, in_channels, width, dim, patch, layers, lmax, d_state, dropout):
        super().__init__()
        self.stem = nn.Conv1d(in_channels, width, kernel_size=1)
        self.layers = nn.ModuleList(S4Layer(features=width, lmax=lmax, N=d_state, dropout=dropout,
                                            bidirectional=True, layer_norm=True) for _ in range(layers))
        self.patch = nn.Conv1d(width, dim, kernel_size=patch, stride=patch)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        h = F.relu(self.stem(x.transpose(1, 2)))                       # [B, width, L]
        for layer in self.layers:
            h = layer(h.permute(2, 0, 1)).permute(1, 2, 0)             # S4Layer works on [L, B, width]
        return self.norm(self.patch(h).transpose(1, 2))                # [B, L / patch, dim]


class CrossAttention(nn.Module):
    """Cross-attention of the block's hidden state [B, C, L] to the neighbour tokens (zero output at start)."""

    def __init__(self, channels, dim, heads, include_self=False):
        super().__init__()
        if include_self and channels != dim:
            raise ValueError("self-attention needs the block width equal to the token width")
        self.heads = heads
        self.include_self = include_self
        self.norm = nn.LayerNorm(channels)
        self.q = nn.Linear(channels, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.out = nn.Linear(dim, channels)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, h, context, query_rope, key_rope):
        B, _, L = h.shape
        tokens = context["tokens"]
        N = tokens.shape[1]
        x = self.norm(h.transpose(1, 2))                                                      # [B, L, C]
        q = self.q(x).view(B, L, self.heads, -1).transpose(1, 2)                              # [B, H, L, d]
        k = self.k(tokens).view(B, N, self.heads, -1).transpose(1, 2)                         # [B, H, N, d]
        v = self.v(tokens).view(B, N, self.heads, -1).transpose(1, 2)
        q, k = rotate(q, *query_rope), rotate(k, *key_rope)
        if not self.include_self:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=context["mask"][:, None, None, :])
            a = self.out(a.transpose(1, 2).reshape(B, L, -1)) * context["any"][:, None, None]
            return h + a.transpose(1, 2)
        # self: keys / values also from t's own samples (always present), then the neighbour tokens
        k_t = rotate(self.k(x).view(B, L, self.heads, -1).transpose(1, 2), *query_rope)
        v_t = self.v(x).view(B, L, self.heads, -1).transpose(1, 2)
        mask = torch.cat((torch.ones(B, L, dtype=torch.bool, device=h.device), context["neighbour_mask"]), dim=1)
        a = F.scaled_dot_product_attention(q, torch.cat((k_t, k), dim=2), torch.cat((v_t, v), dim=2),
                                           attn_mask=mask[:, None, None, :])
        return h + self.out(a.transpose(1, 2).reshape(B, L, -1)).transpose(1, 2)


def block_with_attention(block, attention, x, embed, context, query_rope, key_rope):
    """Residual_block.forward of TSImputers/SSSDS4Imputer.py with the attention between S41 and S42."""
    B, C, L = x.shape
    h = x + block.fc_t(embed).view([B, block.res_channels, 1])
    h = block.conv_layer(h)
    h = block.S41(h.permute(2, 0, 1)).permute(1, 2, 0)
    h = attention(h, context, query_rope, key_rope)
    h = block.S42(h.permute(2, 0, 1)).permute(1, 2, 0)
    out = torch.tanh(h[:, :block.res_channels, :]) * torch.sigmoid(h[:, block.res_channels:, :])
    return (x + block.res_conv(out)) * math.sqrt(0.5), block.skip_conv(out)


class ContextSSSDS4Imputer(SSSDS4Imputer):
    """SSSDS4Imputer whose residual blocks also attend to the neighbouring windows (see the module doc)."""

    def __init__(self, in_channels, res_channels, skip_channels, out_channels, num_res_layers,
                 diffusion_step_embed_dim_in, diffusion_step_embed_dim_mid, diffusion_step_embed_dim_out,
                 s4_lmax, s4_d_state, s4_dropout, s4_bidirectional, s4_layernorm, *,
                 context_channels, patch_samples, encoder_layers, heads, rope_periods_s, attention="cross"):
        super().__init__(in_channels, res_channels, skip_channels, out_channels, num_res_layers,
                         diffusion_step_embed_dim_in, diffusion_step_embed_dim_mid, diffusion_step_embed_dim_out,
                         s4_lmax, s4_d_state, s4_dropout, s4_bidirectional, s4_layernorm)
        dim = 2 * res_channels                                       # width of h between S41 and S42
        if s4_lmax % patch_samples:
            raise ValueError("patch_samples must divide the window length")
        if dim % heads or (dim // heads) % 2:
            raise ValueError("heads must divide 2 * res_channels into an even head size")

        def encoder():
            return ContextEncoder(context_channels, res_channels, dim, patch_samples, encoder_layers, s4_lmax,
                                  s4_d_state, s4_dropout)

        if attention not in ("cross", "self"):
            raise ValueError("attention must be 'cross' or 'self'")
        self.attention = attention
        self.context_prev, self.context_next = encoder(), encoder()
        self.cross_attention = nn.ModuleList(CrossAttention(dim, dim, heads, include_self=attention == "self")
                                             for _ in range(num_res_layers))
        self.times = dict(query=query_times(s4_lmax), previous=token_times(s4_lmax, patch_samples, -1),
                          next=token_times(s4_lmax, patch_samples, +1))
        periods = rope_periods(dim // heads, *rope_periods_s)
        keys = torch.cat((self.times["previous"], self.times["next"]))
        for name, times in (("query", self.times["query"]), ("key", keys)):
            cos, sin = rope_angles(times, periods)
            self.register_buffer(f"{name}_cos", cos.float(), persistent=False)
            self.register_buffer(f"{name}_sin", sin.float(), persistent=False)

    def encode_context(self, neighbours, available):
        """neighbours [B, 2, L, C] (previous, next) and available [B, 2] -> what forward needs.

        Computed once per batch (the neighbours are clean, so they do not change across diffusion steps).
        """
        tokens = torch.cat((self.context_prev(neighbours[:, 0]), self.context_next(neighbours[:, 1])), dim=1)
        per_side = tokens.shape[1] // 2
        neighbour_mask = available.bool().repeat_interleave(per_side, dim=1)
        any_neighbour = neighbour_mask.any(dim=1)
        mask = neighbour_mask | ~any_neighbour[:, None]    # cross, no neighbour: attend anywhere, output zeroed
        return dict(tokens=tokens, mask=mask, neighbour_mask=neighbour_mask, any=any_neighbour.to(tokens.dtype))

    def forward(self, input_data, timesteps, context=None):
        if context is None:
            return super().forward(input_data, timesteps)
        x = self.init_conv(input_data.permute((0, 2, 1)))
        group = self.residual_layer
        embed = calc_diffusion_step_embedding(timesteps, group.diffusion_step_embed_dim_in)
        embed = swish(group.fc_t2(swish(group.fc_t1(embed))))
        query_rope, key_rope = (self.query_cos, self.query_sin), (self.key_cos, self.key_sin)
        h, skip = x, 0
        for block, attention in zip(group.residual_blocks, self.cross_attention):
            h, skip_n = block_with_attention(block, attention, h, embed, context, query_rope, key_rope)
            skip = skip + skip_n
        return self.final_conv(skip * math.sqrt(1.0 / group.num_res_layers))
