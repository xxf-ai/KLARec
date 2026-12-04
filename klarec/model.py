"""KLARec: Kalman Linear Attention for sequential recommendation.

Public entry point: :class:`KLARec`.

Each ``KLARecLayer`` turns the item-embedding sequence into per-position
observation/dynamics parameters (which depend **only** on the current item, as
required for the scan to be valid), runs the diagonal Kalman belief filter of
``klarec.kalman``, and reads the posterior mean out into a recommendation
representation.

Two belief parameterisations are supported:

``state_expansion = 1``  (default, "vector" belief)
    latent interest ``z in R^D`` with one precision per dimension and a
    per-dimension observation operator ``c_k in R^D``.

``state_expansion = N > 1``  (full KLA state expansion)
    latent interest ``Z in R^{N x D}`` (an associative memory of ``N`` slots),
    a per-slot observation operator ``c_k in R^N``, and a linear-attention
    readout ``h_k = sum_n q_k[n] * mu_k[n, :]``.  Different slots carry
    different retention / process noise, i.e. multi-timescale memory.

Variants (``args.variant``) are the ablations required by the research note:
``kla`` (full), ``no_state_unc``, ``fixed_obs_prec``, ``det_mixer``.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kalman import kalman_filter, kalman_filter_matrix

_SOFTPLUS1 = math.log(math.e - 1.0)   # softplus^{-1}(1)
_LOGIT09 = math.log(9.0)              # logit(0.9)


class KLARecLayer(nn.Module):
    def __init__(self, args, variant="kla"):
        super().__init__()
        self.hidden_size = args.hidden_units
        self.variant = variant
        self.precision_mode = getattr(args, "precision_mode", "sequential")
        self.time_aware = getattr(args, "time_aware", False)
        self.static_s2 = bool(getattr(args, "static_s2", False))
        self.track_stats = bool(getattr(args, "track_stats", False))
        self.ou_drift = bool(getattr(args, "ou_drift", False))
        self.ou_drift_mode = getattr(args, "ou_drift_mode", "prior")
        self.ablate = getattr(args, "ablate", "full")
        self.tau_ref = float(getattr(args, "tau_ref", 1.0) or 1.0)
        self.drift_w = None
        self.expand = int(getattr(args, "state_expansion", 1))
        D = self.hidden_size
        N = self.expand

        if variant != "kla" and N > 1:
            raise ValueError("state_expansion > 1 is only implemented for variant='kla'")

        self.input_norm = nn.LayerNorm(D)
        if variant != "kla_orig":
            self.proj_v = nn.Linear(D, D)

        if variant == "kla_orig":
            # Plain KLA cell: the observation IS the current representation, the
            # observation precision is a shared per-dimension parameter and the
            # dynamics (retention / process noise) are global, input-independent
            # constants.  No query gate, no timestamps.
            self.proj_c = nn.Linear(D, D)
            self.lam_obs_raw = nn.Parameter(torch.full((D,), _SOFTPLUS1))
            self.a_raw = nn.Parameter(torch.full((D,), _LOGIT09))
            self.q_raw = nn.Parameter(torch.full((D,), _SOFTPLUS1))
            self.lam0_raw = nn.Parameter(torch.full((D,), _SOFTPLUS1))
            nn.init.constant_(self.proj_c.bias, 1.0)
            self.kla_query_readout = bool(getattr(args, "kla_query_readout", False))
            if self.kla_query_readout:
                self.proj_v = nn.Linear(D, D)
                self.proj_read = nn.Linear(D, D)
            if self.time_aware:
                # time-aware OU on top of the plain KLA cell: a = e^{-gamma dt},
                # q = s2 (1 - a^2), both with *global* (input-independent) params
                self.gamma_raw = nn.Parameter(torch.zeros(D))
                self.s2_raw = nn.Parameter(torch.zeros(D))
                if self.ou_drift:
                    self.drift_w = nn.Parameter(torch.zeros(D))
        elif variant != "det_mixer":
            if N > 1:
                self.obs_operator = getattr(args, "obs_operator", "slot")
                if self.obs_operator == "slot_dim":
                    self.proj_c = nn.Linear(D, N * D)   # per-slot, per-dimension
                else:
                    self.proj_c = nn.Linear(D, N)       # per-slot scalar (KLA)
                self.proj_a = nn.Linear(D, N)      # per-slot retention
                self.proj_q = nn.Linear(D, N)      # per-slot process noise
                self.lam0_raw = nn.Parameter(torch.full((N, D), _SOFTPLUS1))
                if self.time_aware:
                    self.gamma_raw = nn.Parameter(torch.zeros(N))
            else:
                self.proj_c = nn.Linear(D, D)
                self.proj_a = nn.Linear(D, D)
                self.proj_q = nn.Linear(D, D)
                self.lam0_raw = nn.Parameter(torch.full((D,), _SOFTPLUS1))
                if self.time_aware:
                    self.gamma_raw = nn.Parameter(torch.zeros(D))
                    if self.static_s2:
                        self.s2_raw = nn.Parameter(torch.zeros(D))
            self.proj_lam = nn.Linear(D, D)        # observation precision
            self.ablate = getattr(args, "ablate", "full")
            if self.ablate in ("kalman_notime",):
                self.a_const_raw = nn.Parameter(torch.full((D,), _LOGIT09))
            if self.ablate in ("kalman_notime", "kalman_td_constq"):
                self.q_const_raw = nn.Parameter(torch.full((D,), _SOFTPLUS1))
            if self.time_aware and self.ou_drift and N == 1:
                # non-stationary OU: the elapsed time also *shifts* the prior mean
                # through a free linear term w * tau_k (tau = the same dt the
                # retention uses, i.e. log1p(dt) when --dt_log1p is on).
                self.drift_w = nn.Parameter(torch.zeros(D))
            # vector belief: one query per dimension; matrix belief: one query
            # per slot (linear-attention readout)
            self.proj_read = nn.Linear(D, N if N > 1 else D)

            # biases are chosen so that at initialisation the filter is active:
            # c ~ tanh(1) = 0.76, lam_obs ~ 0.69, a ~ 0.9, q ~ 1.0
            nn.init.constant_(self.proj_c.bias, 1.0)
            nn.init.constant_(self.proj_lam.bias, 0.0)
            nn.init.constant_(self.proj_a.bias, _LOGIT09)
            nn.init.constant_(self.proj_q.bias, _SOFTPLUS1)
            if variant == "fixed_obs_prec":
                self.obs_prec_raw = nn.Parameter(torch.tensor(_SOFTPLUS1))

            # Optional multi-timescale initialisation of the memory slots.
            #
            # For a diagonal Kalman filter the steady-state gain is
            #   K = phi / lam*,  lam* = phi / K,
            # and the prior precision is lam^- = lam*/(a^2 + q lam*) = lam*(1-K).
            # Solving for the process noise gives
            #   q = K (1/(1-K) - a^2) / phi .
            # Choosing K = 1 - a therefore makes slot n an exponential moving
            # average with horizon 1/(1-a) steps; horizons are spaced
            # geometrically between 2 and `slot_horizon_max`.
            if N > 1 and getattr(args, "slot_init", "uniform") == "ema":
                h_max = float(getattr(args, "slot_horizon_max", 200.0))
                horizons = 2.0 * (h_max / 2.0) ** torch.linspace(0.0, 1.0, N)
                a_grid = (1.0 - 1.0 / horizons).clamp(0.05, 0.9999)
                k_grid = 1.0 - a_grid
                phi0 = math.tanh(1.0) ** 2 * math.log(2.0)      # c^2 * lam_obs at init
                q_grid = (k_grid * (1.0 / (1.0 - k_grid) - a_grid ** 2) / phi0).clamp_min(1e-6)
                with torch.no_grad():
                    self.proj_a.bias.copy_(torch.log(a_grid / (1.0 - a_grid)))
                    self.proj_q.bias.copy_(torch.log(torch.expm1(q_grid - 1e-4).clamp_min(1e-8)))
        else:
            self.proj_g = nn.Linear(D, D)
            self.proj_read = nn.Linear(D, D)
            nn.init.constant_(self.proj_g.bias, _LOGIT09)

        self.out = nn.Linear(D, D)
        self.layer_norm = nn.LayerNorm(D)
        self.dropout = nn.Dropout(args.dropout)
        self.readout_gate = bool(getattr(args, "readout_gate", False)) and N > 1
        if self.readout_gate:
            # per-dimension gate on the slot mixture, restoring the
            # dimension-wise expressiveness of the vector readout
            self.proj_gate = nn.Linear(D, D)
        self.last_stats = {}

    # ------------------------------------------------------------------
    def _params(self, x, delta_t=None):
        """Per-position observation / dynamics parameters, shape (B, L, ...)."""
        if self.variant == "kla_orig":
            b, l, d = x.shape
            c = torch.tanh(self.proj_c(x))                       # (-1, 1)
            lam_obs = F.softplus(self.lam_obs_raw).view(1, 1, -1).expand(b, l, d) + 1e-4
            if self.time_aware and delta_t is not None:
                gamma = F.softplus(self.gamma_raw).view(1, 1, -1) + 1e-4
                dt = (delta_t.unsqueeze(-1) / self.tau_ref).clamp_min(0.0)
                a = torch.exp(-gamma * dt)
                s2 = F.softplus(self.s2_raw).view(1, 1, -1) + 1e-4
                q = (s2 * (1.0 - a * a)).clamp_min(1e-4)
            else:
                a = torch.sigmoid(self.a_raw).view(1, 1, -1).expand(b, l, d)
                q = F.softplus(self.q_raw).view(1, 1, -1).expand(b, l, d) + 1e-4
            lam0 = F.softplus(self.lam0_raw) + 1e-4
            v = self.proj_v(x) if self.kla_query_readout else x
            return v, c, lam_obs, a, q, lam0

        v = self.proj_v(x)
        c = torch.tanh(self.proj_c(x))                          # (-1, 1)
        if self.expand > 1 and getattr(self, "obs_operator", "slot") == "slot_dim":
            c = c.view(x.size(0), x.size(1), self.expand, self.hidden_size)
        lam_obs = F.softplus(self.proj_lam(x)) + 1e-4
        if self.variant == "fixed_obs_prec":
            const = F.softplus(self.obs_prec_raw) + 1e-4
            lam_obs = const.expand_as(lam_obs)

        if self.time_aware and delta_t is not None:
            # OU discretisation: a = e^{-gamma dt}, q = sigma^2 (1 - e^{-2 gamma dt});
            # sigma^2 is static (--static_s2) or predicted from the input
            gamma = F.softplus(self.gamma_raw).view(1, 1, -1) + 1e-4
            dt = (delta_t.unsqueeze(-1) / self.tau_ref).clamp_min(0.0)
            a = torch.exp(-gamma * dt)
            if getattr(self, "static_s2", False):
                sigma2 = F.softplus(self.s2_raw).view(1, 1, -1) + 1e-4
                sigma2 = sigma2.expand_as(a)
            else:
                sigma2 = F.softplus(self.proj_q(x)) + 1e-4
            q = (sigma2 * (1.0 - a * a)).clamp_min(1e-4)
        else:
            a = torch.sigmoid(self.proj_a(x))
            q = F.softplus(self.proj_q(x)) + 1e-4

        ab = self.ablate
        if ab != "full":
            dt = (delta_t.unsqueeze(-1) / self.tau_ref).clamp_min(0.0) if delta_t is not None else None
            gamma = F.softplus(self.gamma_raw).view(1, 1, -1) + 1e-4
            sig2 = F.softplus(self.proj_q(x)) + 1e-4
            if ab == "dr":                       # no time, no noise, no precision
                a = torch.sigmoid(self.proj_a(x))
                q = torch.zeros_like(a)
            elif ab == "tadr":                   # time decay only, still deterministic
                a = torch.exp(-gamma * dt) if dt is not None else torch.sigmoid(self.proj_a(x))
                q = torch.zeros_like(a)
            elif ab == "kalman_notime":          # precision, but constant a / q
                a = torch.sigmoid(self.a_const_raw).view(1, 1, -1).expand_as(c)
                q = (F.softplus(self.q_const_raw).view(1, 1, -1) + 1e-4).expand_as(c)
            elif ab == "kalman_td_constq":       # time decay, constant q
                a = torch.exp(-gamma * dt) if dt is not None else torch.sigmoid(self.proj_a(x))
                q = (F.softplus(self.q_const_raw).view(1, 1, -1) + 1e-4).expand_as(a)
            elif ab == "kalman_timeq":           # time-dependent q, no time decay
                a = torch.sigmoid(self.proj_a(x))
                q = (sig2 * (1.0 - torch.exp(-2.0 * gamma * dt))).clamp_min(1e-4) \
                    if dt is not None else sig2

        lam0 = F.softplus(self.lam0_raw) + 1e-4
        return v, c, lam_obs, a, q, lam0

    # ------------------------------------------------------------------
    def forward(self, x, mask, delta_t=None):
        """x: (B, L, D) -> (B, L, D).  ``mask`` is True on valid positions."""
        x = self.input_norm(x)
        lam = None

        if self.variant == "det_mixer":
            v = torch.tanh(self.proj_v(x))
            gate = torch.sigmoid(self.proj_g(x))
            h = x.new_zeros(x.size(0), self.hidden_size)
            outs = []
            for k in range(x.size(1)):
                g = gate[:, k]
                cand = g * h + (1.0 - g) * v[:, k]
                m = mask[:, k].unsqueeze(-1)
                h = torch.where(m, cand, h)
                outs.append(h)
            mu = torch.stack(outs, 1)
            h_in = self.proj_read(x) * mu

        elif self.expand > 1:
            v, c, lam_obs, a, q, lam0 = self._params(x, delta_t)
            mu, lam = kalman_filter_matrix(v, c, lam_obs, a, q, lam0, mask=mask)
            q_read = torch.sigmoid(self.proj_read(x))           # (B, L, N)
            h_in = torch.einsum("bln,blnd->bld", q_read, mu)
            if self.readout_gate:
                h_in = h_in * self.proj_gate(x)

        else:
            v, c, lam_obs, a, q, lam0 = self._params(x, delta_t)
            drift = None
            if self.drift_w is not None and delta_t is not None:
                drift = (delta_t.unsqueeze(-1) / self.tau_ref) * self.drift_w
            if drift is not None and self.ou_drift_mode == "obs":
                v = v + drift
                drift = None
            if self.ablate in ("dr", "tadr"):
                mu = self._deterministic_update(v, a, mask, drift=drift)
                lam = None
            elif self.variant == "no_state_unc":
                mu, lam = self._static_precision_update(
                    v, c, lam_obs, a, q, lam0, mask,
                    drift=drift if self.ou_drift_mode in ("prior", "both") else None)
            else:
                mu, lam = kalman_filter(v, c, lam_obs, a, q, lam0, mask=mask,
                                        mode=self.precision_mode,
                                        drift=drift if self.ou_drift_mode in ("prior", "both") else None)
                if drift is not None and self.ou_drift_mode in ("posterior", "both"):
                    # the time gap shifts the state itself, before the readout and
                    # without being damped by the Kalman gain
                    mu = mu + drift
            if self.variant == "kla_orig" and not self.kla_query_readout:
                h_in = mu                                   # no query gate
            else:
                q_read = self.proj_read(x)
                h_in = q_read * mu

        if (not self.training) and self.track_stats:
            with torch.no_grad():
                # mu is (B, L, D) for a vector belief and (B, L, N, D) for a
                # matrix belief: build the broadcastable mask to match
                m = mask.view(mask.size(0), mask.size(1), *([1] * (mu.dim() - 2)))
                m = m.to(mu.dtype)
                self.last_stats = {
                    "mu_abs": (mu.abs() * m).sum().item() / m.sum().clamp_min(1).item(),
                    "lam": (lam.mean().item() if lam is not None else float("nan")),
                }

        h = self.out(h_in)
        return self.layer_norm(self.dropout(h))

    # ------------------------------------------------------------------
    def _deterministic_update(self, v, a, mask, drift=None):
        """Fully deterministic recurrence: mu_k = a*mu + (1-a)*v (+ drift)."""
        B, L, D = v.shape
        mu = torch.zeros(B, D, dtype=v.dtype, device=v.device)
        outs = []
        for k in range(L):
            m = mask[:, k].unsqueeze(-1)
            cand = a[:, k] * mu + (1.0 - a[:, k]) * v[:, k]
            if drift is not None:
                cand = cand + drift[:, k]
            mu = torch.where(m, cand, mu)
            outs.append(mu)
        return torch.stack(outs, 1)

    # ------------------------------------------------------------------
    def _static_precision_update(self, v, c, lam_obs, a, q, lam0, mask, drift=None):
        """Ablation: the state precision is *not* accumulated over history."""
        B, L, D = v.shape
        mu = torch.zeros(B, D, dtype=v.dtype, device=v.device)
        lam = lam0.expand(B, D).clone()
        mus, lams = [], []
        for k in range(L):
            m = mask[:, k].unsqueeze(-1)
            lam_pred = lam0.expand(B, D)
            lam_new = lam_pred + c[:, k] * c[:, k] * lam_obs[:, k]
            d_k = drift[:, k] if drift is not None else 0.0
            eta = lam_pred * (a[:, k] * mu + d_k) + c[:, k] * lam_obs[:, k] * v[:, k]
            mu_new = eta / lam_new.clamp_min(1e-8)
            mu = torch.where(m, mu_new, mu)
            lam = torch.where(m, lam_new, lam)
            mus.append(mu)
            lams.append(lam)
        return torch.stack(mus, 1), torch.stack(lams, 1)


class KLARecEncoder(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.blocks = nn.ModuleList([
            KLARecLayer(args, variant=getattr(args, "variant", "kla"))
            for _ in range(args.num_blocks)
        ])
        self.bias = nn.Parameter(torch.zeros(args.num_items + 1))

    def forward(self, x, embedding_weight, mask, delta_t=None):
        for block in self.blocks:
            x = block(x, mask, delta_t=delta_t)
        return torch.matmul(x, embedding_weight.t()) + self.bias


class KLARecEmbedding(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.token = nn.Embedding(args.num_items + 1, args.hidden_units)
        self.layer_norm = nn.LayerNorm(args.hidden_units)
        self.dropout = nn.Dropout(args.dropout)

    def forward(self, x):
        return self.layer_norm(self.dropout(self.token(x))), x > 0


class KLARec(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.embedding = KLARecEmbedding(args)
        self.encoder = KLARecEncoder(args)
        self.time_features = getattr(args, "time_features", "none")
        if self.time_features == "add_mlp":
            hidden = int(getattr(args, "time_feat_hidden", 0) or args.hidden_units)
            self.time_mlp = nn.Sequential(
                nn.Linear(1, hidden),
                nn.GELU(),
                nn.Linear(hidden, args.hidden_units),
            )
        elif self.time_features == "add":
            # Minimal timestamp feature: one learnable vector that scales the
            # scalar log(1+dt).  No hidden layer, no nonlinearity -- the model
            # only gains the extra interval information itself.
            self.time_w = nn.Parameter(torch.zeros(args.hidden_units))
        self.truncated_normal_init()

    # parameters whose value at initialisation carries meaning: keep them
    _KEEP_INIT = ("lam0_raw", "obs_prec_raw", "gamma_raw",
                  "lam_obs_raw", "a_raw", "q_raw", "time_w")

    def truncated_normal_init(self, std=0.02, lower=-0.04, upper=0.04):
        with torch.no_grad():
            low = (1.0 + math.erf((lower / std) / math.sqrt(2.0))) / 2.0
            high = (1.0 + math.erf((upper / std) / math.sqrt(2.0))) / 2.0
            for name, p in self.named_parameters():
                if "norm" in name:          # LayerNorm weight/bias
                    continue
                if name.endswith("bias"):   # custom bias init is meaningful
                    continue
                if any(k in name for k in self._KEEP_INIT):
                    continue
                p.data.uniform_(2 * low - 1, 2 * high - 1)
                p.data.erfinv_()
                p.data.mul_(std * math.sqrt(2.0))

    def forward(self, x, delta_t=None):
        x, mask = self.embedding(x)
        if self.time_features in ("add", "add_mlp") and delta_t is not None:
            # timestamp-as-feature: x_k <- x_k + f(log(1+dt_k)), masked padding
            t = torch.log1p(delta_t.clamp_min(0.0)).unsqueeze(-1)
            feat = self.time_mlp(t) if self.time_features == "add_mlp" else t * self.time_w
            x = x + feat * mask.unsqueeze(-1).to(x.dtype)
        return self.encoder(x, self.embedding.token.weight, mask, delta_t=delta_t)
