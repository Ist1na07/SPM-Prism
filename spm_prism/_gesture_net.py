# Derived from SPM Rating (Copyright (c) 2026 Ist1na), MIT License.
"""Frozen GestSev capacity-response network for inference."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DilatedResBlock(nn.Module):
    def __init__(self, d_model: int, dilation: int, kernel_size: int = 5, dropout: float = 0.1):
        super().__init__()
        pad = dilation * (kernel_size - 1) // 2
        self.norm1 = nn.LayerNorm(d_model)
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size, padding=pad, dilation=dilation)
        self.norm2 = nn.LayerNorm(d_model)
        self.conv2 = nn.Conv1d(d_model, d_model, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D), mask: (B, L) bool/float
        m = mask.unsqueeze(-1).to(x.dtype)
        h = F.gelu(self.norm1(x)) * m
        h = self.conv1(h.transpose(1, 2)).transpose(1, 2) * m
        h = F.gelu(self.norm2(h)) * m
        h = self.drop(self.conv2(h.transpose(1, 2)).transpose(1, 2)) * m
        return (x + h) * m


class CapacityResponseReadout(nn.Module):
    """Monotone Capacity-Response Field solved via vectorized bisection + exact IFT gradients."""

    def __init__(self, feat_dim: int, n_axes: int = 6, mode: str = "cap_field", gamma: float = 0.96):
        super().__init__()
        if mode not in ("cap_field", "cap_field_nodisp", "fixed_gaa"):
            raise ValueError(f"Unknown readout mode: {mode}")
        self.mode = mode
        self.n_axes = n_axes
        self.gamma = float(gamma)
        self.use_dispersion = (mode == "cap_field")

        # Per-event local demand d_i (anchored monotonically to site_logit_cl0 + local/ctx net)
        self.d_net = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, 32),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(32, 1),
        )
        self.raw_d_site_scale = nn.Parameter(torch.tensor(0.54))  # softplus(0.54) ~ 1.0
        self.d_bias = nn.Parameter(torch.tensor(0.0))

        # 2-component monotone response field parameters
        self.comp_head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, 24),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(24, 4),  # [c0_raw, c1_raw, kappa0_raw, kappa1_raw]
        )
        self.b_comp = nn.Parameter(torch.tensor([-1.5, 0.5]))
        self.log_w_tail = nn.Parameter(torch.tensor(0.0))  # sigmoid(0)=0.5 initial relative LN tail weight

        # Learnable specialist skillset dispersion sigma_skill in (0, 0.85)
        self.raw_sigma_skill = nn.Parameter(torch.tensor(0.0))

        # Deterministic 2K=12 antithetic centered specialist unit vectors: +/- (e_k - 1/K)
        eye = np.eye(n_axes, dtype=np.float32) - (1.0 / float(n_axes))
        archetypes = np.concatenate([eye, -eye], axis=0)  # (2K, K)
        self.register_buffer("archetypes", torch.from_numpy(archetypes))

    def event_field(self, ev_feat: torch.Tensor, site_logit_cl0: torch.Tensor, mask: torch.Tensor, is_rel: torch.Tensor):
        d = F.softplus(self.raw_d_site_scale) * site_logit_cl0 + self.d_bias + 0.25 * self.d_net(ev_feat).squeeze(-1)
        if self.mode == "fixed_gaa":
            c = torch.empty((*d.shape, 1), dtype=d.dtype, device=d.device)
            c.fill_(0.25)
            kappa = torch.empty_like(c)
            kappa.fill_(1.20)
            b = torch.tensor([-2.0], dtype=d.dtype, device=d.device)
            w_ev = mask.to(d.dtype)
            return d, c, kappa, b, w_ev

        p = self.comp_head(ev_feat)
        # Strict floor sum >= 0.30 >> (1 - gamma = 0.04) guarantees exact root bracketing
        c0 = 0.18 + 0.22 * torch.sigmoid(p[..., 0:1])
        c1 = 0.12 + 0.38 * torch.sigmoid(p[..., 1:2])
        c = torch.cat([c0, c1], dim=-1)  # (B, L, 2)
        kappa = F.softplus(p[..., 2:]) + 0.25  # (B, L, 2) >= 0.25
        b = self.b_comp  # (2,)
        w_tail = torch.sigmoid(self.log_w_tail)
        w_ev = torch.where(is_rel, w_tail, torch.ones_like(d)) * mask.to(d.dtype)
        return d, c, kappa, b, w_ev

    def solve_from_field(
        self,
        d: torch.Tensor,         # (B, L)
        q_skill: torch.Tensor,   # (B, L, K)
        c: torch.Tensor,         # (B, L, M)
        kappa: torch.Tensor,     # (B, L, M)
        b: torch.Tensor,         # (M,)
        w_ev: torch.Tensor,      # (B, L) masked
        mask: torch.Tensor,      # (B, L)
    ) -> dict[str, torch.Tensor]:
        B, L = d.shape
        target_loss = 1.0 - self.gamma
        w_sum = w_ev.sum(dim=1, keepdim=True).clamp(min=1.0)  # (B, 1)

        if self.use_dispersion:
            sigma = 0.85 * torch.sigmoid(self.raw_sigma_skill)
            # delta_arch: (B, L, 2K) = q_skill @ (archetypes * sigma)^T
            arch_vecs = self.archetypes * sigma  # (A, K)
            delta_arch = torch.einsum("blk,ak->bla", q_skill, arch_vecs)
        else:
            sigma = d.new_zeros(())
            delta_arch = d.new_zeros((B, L, 1))

        d_eff = d.unsqueeze(-1) - delta_arch  # (B, L, A)
        A = d_eff.shape[-1]

        def eval_loss_and_deriv(s_ba: torch.Tensor):
            # s_ba: (B, A) -> diff: (B, L, A, 1)
            diff = (d_eff - s_ba.unsqueeze(1)).unsqueeze(-1)
            arg = kappa.unsqueeze(2) * diff + b.view(1, 1, 1, -1)  # (B, L, A, M)
            p_m = torch.sigmoid(arg)
            ell = (c.unsqueeze(2) * p_m).sum(dim=-1)  # (B, L, A)
            loss_ba = (w_ev.unsqueeze(-1) * ell).sum(dim=1) / w_sum  # (B, A)
            deriv_ev = (c.unsqueeze(2) * kappa.unsqueeze(2) * p_m * (1.0 - p_m)).sum(dim=-1)  # (B, L, A)
            deriv_neg_ba = (w_ev.unsqueeze(-1) * deriv_ev).sum(dim=1) / w_sum  # (B, A) > 0
            return loss_ba, deriv_neg_ba

        with torch.no_grad():
            d_min = d_eff.masked_fill(~mask.unsqueeze(-1), 1e6).min(dim=1).values
            d_max = d_eff.masked_fill(~mask.unsqueeze(-1), -1e6).max(dim=1).values
            lo = d_min - 22.0
            hi = d_max + 22.0
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                l_mid, _ = eval_loss_and_deriv(mid)
                too_hard = l_mid > target_loss
                lo = torch.where(too_hard, mid, lo)
                hi = torch.where(too_hard, hi, mid)
            s_star = 0.5 * (lo + hi)

        loss_at_s, deriv_neg = eval_loss_and_deriv(s_star)
        # IFT exact derivative: ds*/dtheta = + (dL/dtheta) / (-dL/ds)
        s_diff_ba = s_star + (loss_at_s - target_loss) / deriv_neg.clamp(min=1e-4).detach()
        s_diff = s_diff_ba.mean(dim=-1)  # (B,)
        raw_pub = F.softplus(s_diff + 4.0) + 1e-3
        return dict(
            raw_pub=raw_pub,
            log_raw=torch.log1p(raw_pub),
            s_diff=s_diff,
            s_arch=s_diff_ba,
            d_ev=d,
            sigma_skill=sigma,
            mean_loss_err=(loss_at_s - target_loss).abs().max(),
        )

    def forward(
        self,
        ev_feat: torch.Tensor,
        site_logit_cl0: torch.Tensor,
        q_skill: torch.Tensor,
        mask: torch.Tensor,
        is_rel: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        d, c, kappa, b, w_ev = self.event_field(ev_feat, site_logit_cl0, mask, is_rel)
        return self.solve_from_field(d, q_skill, c, kappa, b, w_ev, mask)


class GestSev(nn.Module):
    """Capacity path only; no player, replay target, or auxiliary head input."""

    def __init__(self):
        super().__init__()
        self.local_in = nn.Sequential(nn.Linear(77, 32), nn.LayerNorm(32), nn.GELU())
        self.local_blk = DilatedResBlock(32, dilation=1, kernel_size=3, dropout=0.05)
        self.ctx_in = nn.Sequential(nn.Linear(77, 64), nn.LayerNorm(64), nn.GELU())
        self.ctx_blocks = nn.ModuleList([
            DilatedResBlock(64, dilation=d, kernel_size=5) for d in (1, 2, 4, 8, 16, 32)
        ])
        site = 77 + 32 + 64 + 1
        self.head_mlp = self._site(site)
        self.tail_mlp = self._site(site)
        self.skill_head = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 32), nn.GELU(), nn.Linear(32, 6))
        self.cap_readout = CapacityResponseReadout(98, n_axes=6, mode="cap_field", gamma=.96)

    @staticmethod
    def _site(dim):
        return nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 48), nn.GELU(), nn.Linear(48, 1))

    def forward(self, x, mask, is_release):
        mf = mask.unsqueeze(-1).to(x.dtype)
        local = self.local_blk(self.local_in(x) * mf, mask)
        ctx = self.ctx_in(x) * mf
        for block in self.ctx_blocks:
            ctx = block(ctx, mask)
        h = torch.cat([local, ctx], dim=-1)
        skills = F.softmax(self.skill_head(h), dim=-1) * mf
        neutral = torch.zeros_like(x[..., :1])
        site = torch.cat([x, local, ctx, neutral], dim=-1)
        logits = torch.where(is_release, self.tail_mlp(site).squeeze(-1), self.head_mlp(site).squeeze(-1))
        logits = logits.masked_fill(~mask, 0.)
        ev = torch.cat([h, logits.unsqueeze(-1), is_release.unsqueeze(-1).to(x.dtype)], dim=-1)
        return self.cap_readout(ev, logits, skills, mask, is_release)
