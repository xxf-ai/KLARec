"""Kalman belief updates in information form (the core of KLARec).

Includes:
- ``kalman_filter_sequential``: exact reference sequential filter.
- ``kalman_filter_parallel``: work-efficient O(L*D) Blelloch two-stage scan
  (default) or Hillis-Steele O(L*log(L)*D) scan (``scan_algo="hillis_steele"``),
  with L1 projective rescaling on Möbius matrices and consistent epsilon floors.
"""
from __future__ import annotations

import torch

EPS = 1e-8
_PROJ_EPS = 1e-30


# --------------------------------------------------------------------------
# elementary steps
# --------------------------------------------------------------------------
def precision_predict(lam_prev: torch.Tensor, a2: torch.Tensor, q: torch.Tensor,
                      eps: float = EPS) -> torch.Tensor:
    """Prior precision ``lam^- = lam / (a^2 + q * lam)`` (>= 0)."""
    return lam_prev / (a2 + q * lam_prev).clamp_min(eps)


def precision_correct(lam_pred: torch.Tensor, c: torch.Tensor,
                      lam_obs: torch.Tensor) -> torch.Tensor:
    """Posterior precision ``lam = lam^- + c^2 * lam_obs``."""
    return lam_pred + c * c * lam_obs


def mean_correct(mu_prev: torch.Tensor, a: torch.Tensor, c: torch.Tensor,
                 lam_obs: torch.Tensor, v: torch.Tensor,
                 lam_pred: torch.Tensor, lam_new: torch.Tensor,
                 eps: float = EPS, drift: torch.Tensor | None = None) -> torch.Tensor:
    """Posterior mean ``mu = (lam^- * (a * mu + drift) + c * lam_obs * v) / lam``."""
    eta = lam_pred * (a * mu_prev + (drift if drift is not None else 0.0)) + c * lam_obs * v
    return eta / lam_new.clamp_min(eps)


def mobius_coeffs(a2: torch.Tensor, q: torch.Tensor, phi: torch.Tensor):
    """Coefficients of ``lam -> (A lam + B) / (C lam + D)``."""
    return 1.0 + q * phi, a2 * phi, q, a2


def apply_mobius(A, B, C, D, lam, eps: float = _PROJ_EPS):
    return (A * lam + B) / (C * lam + D).clamp_min(eps)


# --------------------------------------------------------------------------
# sequential filter (reference implementation)
# --------------------------------------------------------------------------
def kalman_filter_sequential(v: torch.Tensor, c: torch.Tensor, lam_obs: torch.Tensor,
                             a: torch.Tensor, q: torch.Tensor,
                             lam0: torch.Tensor, mask: torch.Tensor | None = None,
                             mu0: torch.Tensor | None = None,
                             eps: float = EPS, drift: torch.Tensor | None = None):
    B, L, D = v.shape
    mu = torch.zeros(B, D, dtype=v.dtype, device=v.device) if mu0 is None else mu0.expand(B, D).clone()
    lam = lam0.expand(B, D).clone()

    mus, lams = [], []
    for k in range(L):
        m = mask[:, k].unsqueeze(-1) if mask is not None else None
        a_k, q_k = a[:, k], q[:, k]
        d_k = drift[:, k] if drift is not None else None
        lam_pred = precision_predict(lam, a_k * a_k, q_k, eps)
        lam_new = precision_correct(lam_pred, c[:, k], lam_obs[:, k])
        mu_new = mean_correct(mu, a_k, c[:, k], lam_obs[:, k], v[:, k], lam_pred, lam_new, eps,
                              drift=d_k)
        if m is not None:
            mu_new = torch.where(m, mu_new, mu)
            lam_new = torch.where(m, lam_new, lam)
        mu, lam = mu_new, lam_new
        mus.append(mu)
        lams.append(lam)
    return torch.stack(mus, 1), torch.stack(lams, 1)


# --------------------------------------------------------------------------
# associative scan primitives
# --------------------------------------------------------------------------
def _mobius_compose(A1, B1, C1, D1, A2, B2, C2, D2, normalize: bool = True):
    """Compose earlier M1 with later M2: M2 @ M1, with optional L1 projective rescaling."""
    nA = A2 * A1 + B2 * C1
    nB = A2 * B1 + B2 * D1
    nC = C2 * A1 + D2 * C1
    nD = C2 * B1 + D2 * D1
    if normalize:
        inv_s = 1.0 / (nA + nB + nC + nD).clamp_min(_PROJ_EPS)
        nA = nA * inv_s
        nB = nB * inv_s
        nC = nC * inv_s
        nD = nD * inv_s
    return nA, nB, nC, nD


def _affine_compose(a1, b1, a2, b2):
    """Compose earlier (a1, b1) with later (a2, b2): a2 * (a1 * x + b1) + b2."""
    return a2 * a1, a2 * b1 + b2


def mobius_prefix_scan_hs(A, B, C, D, normalize: bool = True):
    """Hillis-Steele Möbius prefix scan: O(L log L) work, O(log L) depth."""
    n_l = A.shape[1]
    step = 1
    while step < n_l:
        nA, nB, nC, nD = _mobius_compose(
            A[:, :-step], B[:, :-step], C[:, :-step], D[:, :-step],
            A[:, step:], B[:, step:], C[:, step:], D[:, step:],
            normalize=normalize,
        )
        A = torch.cat([A[:, :step], nA], dim=1)
        B = torch.cat([B[:, :step], nB], dim=1)
        C = torch.cat([C[:, :step], nC], dim=1)
        D = torch.cat([D[:, :step], nD], dim=1)
        step *= 2
    return A, B, C, D


def affine_prefix_scan_hs(alpha, beta):
    """Hillis-Steele affine prefix scan: O(L log L) work, O(log L) depth."""
    n_l = alpha.shape[1]
    a, b = alpha, beta
    step = 1
    while step < n_l:
        na, nb = _affine_compose(a[:, :-step], b[:, :-step], a[:, step:], b[:, step:])
        a = torch.cat([a[:, :step], na], dim=1)
        b = torch.cat([b[:, :step], nb], dim=1)
        step *= 2
    return a, b


def mobius_prefix_scan(A, B, C, D, normalize: bool = True, base_len: int = 4):
    """Work-efficient Blelloch inclusive Möbius prefix scan: O(L) work, O(log L) depth.

    Handles arbitrary sequence lengths without power-of-two padding and uses
    projective L1 normalisation on every 2x2 matrix product to bound entries in [0, 1].
    """
    n_l = A.shape[1]
    if n_l <= 1:
        return A, B, C, D
    if n_l <= base_len:
        return mobius_prefix_scan_hs(A, B, C, D, normalize=normalize)

    n_pairs = n_l // 2
    even_end = 2 * n_pairs
    eA, eB, eC, eD = A[:, 0:even_end:2], B[:, 0:even_end:2], C[:, 0:even_end:2], D[:, 0:even_end:2]
    oA, oB, oC, oD = A[:, 1:even_end:2], B[:, 1:even_end:2], C[:, 1:even_end:2], D[:, 1:even_end:2]

    rA, rB, rC, rD = _mobius_compose(eA, eB, eC, eD, oA, oB, oC, oD, normalize=normalize)
    pA, pB, pC, pD = mobius_prefix_scan(rA, rB, rC, rD, normalize=normalize, base_len=base_len)

    if n_pairs > 1:
        uA, uB, uC, uD = _mobius_compose(
            pA[:, :-1], pB[:, :-1], pC[:, :-1], pD[:, :-1],
            eA[:, 1:], eB[:, 1:], eC[:, 1:], eD[:, 1:],
            normalize=normalize,
        )
        evA = torch.cat([eA[:, :1], uA], dim=1)
        evB = torch.cat([eB[:, :1], uB], dim=1)
        evC = torch.cat([eC[:, :1], uC], dim=1)
        evD = torch.cat([eD[:, :1], uD], dim=1)
    else:
        evA, evB, evC, evD = eA, eB, eC, eD

    outA = torch.stack([evA, pA], dim=2).flatten(1, 2)
    outB = torch.stack([evB, pB], dim=2).flatten(1, 2)
    outC = torch.stack([evC, pC], dim=2).flatten(1, 2)
    outD = torch.stack([evD, pD], dim=2).flatten(1, 2)

    if even_end < n_l:
        tA, tB, tC, tD = _mobius_compose(
            pA[:, -1:], pB[:, -1:], pC[:, -1:], pD[:, -1:],
            A[:, -1:], B[:, -1:], C[:, -1:], D[:, -1:],
            normalize=normalize,
        )
        outA = torch.cat([outA, tA], dim=1)
        outB = torch.cat([outB, tB], dim=1)
        outC = torch.cat([outC, tC], dim=1)
        outD = torch.cat([outD, tD], dim=1)
    return outA, outB, outC, outD


def affine_prefix_scan(alpha, beta, base_len: int = 4):
    """Work-efficient Blelloch inclusive affine prefix scan: O(L) work, O(log L) depth."""
    n_l = alpha.shape[1]
    if n_l <= 1:
        return alpha, beta
    if n_l <= base_len:
        return affine_prefix_scan_hs(alpha, beta)

    n_pairs = n_l // 2
    even_end = 2 * n_pairs
    ea, eb = alpha[:, 0:even_end:2], beta[:, 0:even_end:2]
    oa, ob = alpha[:, 1:even_end:2], beta[:, 1:even_end:2]

    ra, rb = _affine_compose(ea, eb, oa, ob)
    pa, pb = affine_prefix_scan(ra, rb, base_len=base_len)

    if n_pairs > 1:
        ua, ub = _affine_compose(pa[:, :-1], pb[:, :-1], ea[:, 1:], eb[:, 1:])
        ev_a = torch.cat([ea[:, :1], ua], dim=1)
        ev_b = torch.cat([eb[:, :1], ub], dim=1)
    else:
        ev_a, ev_b = ea, eb

    out_a = torch.stack([ev_a, pa], dim=2).flatten(1, 2)
    out_b = torch.stack([ev_b, pb], dim=2).flatten(1, 2)

    if even_end < n_l:
        ta, tb = _affine_compose(pa[:, -1:], pb[:, -1:], alpha[:, -1:], beta[:, -1:])
        out_a = torch.cat([out_a, ta], dim=1)
        out_b = torch.cat([out_b, tb], dim=1)
    return out_a, out_b


def kalman_filter_parallel(v, c, lam_obs, a, q, lam0, mask=None, mu0=None,
                           prior_drift=None, eps: float = EPS,
                           scan_algo: str = "blelloch", normalize: bool = True):
    """Exact parallel scan implementation of :func:`kalman_filter_sequential`."""
    B, L, D = v.shape
    a2 = a * a
    phi = c * c * lam_obs
    A, Bc, C, Dc = 1.0 + q * phi, a2 * phi, q, a2
    one = v.new_ones(())
    zero = v.new_zeros(())

    if mask is not None:
        m = mask.unsqueeze(-1)
        A = torch.where(m, A, one)
        Bc = torch.where(m, Bc, zero)
        C = torch.where(m, C, zero)
        Dc = torch.where(m, Dc, one)

    # (1) Precision recurrence via projectively rescaled Möbius prefix scan.
    # Use _PROJ_EPS (not `eps`) on the normalized denominator so projective
    # rescaling cannot trigger premature clamping when `lam` is large.
    if scan_algo == "blelloch":
        pA, pB, pC, pD = mobius_prefix_scan(A, Bc, C, Dc, normalize=normalize)
    elif scan_algo == "hillis_steele":
        pA, pB, pC, pD = mobius_prefix_scan_hs(A, Bc, C, Dc, normalize=normalize)
    else:
        raise ValueError(f"unknown scan_algo: {scan_algo}")

    lam0_b = lam0.view(1, 1, D)
    lam = (pA * lam0_b + pB) / (pC * lam0_b + pD).clamp_min(_PROJ_EPS)

    # (2) Information vector via affine prefix scan, using the exact same `eps`
    # floor on (a^2 + q * lam_{k-1}) and `lam_k` as the sequential reference.
    lam_prev = torch.cat([lam0_b.expand(B, 1, D), lam[:, :-1]], dim=1)
    inv_denom = 1.0 / (a2 + q * lam_prev).clamp_min(eps)
    alpha = a * inv_denom
    beta = c * lam_obs * v
    if prior_drift is not None:
        beta = beta + (lam_prev * inv_denom) * prior_drift

    if mask is not None:
        alpha = torch.where(m, alpha, one)
        beta = torch.where(m, beta, zero)

    if scan_algo == "blelloch":
        a_prod, b_prod = affine_prefix_scan(alpha, beta)
    else:
        a_prod, b_prod = affine_prefix_scan_hs(alpha, beta)

    # (3) Posterior mean recovery
    if mu0 is None:
        eta = b_prod
    else:
        eta = a_prod * (lam0_b * mu0.view(1, 1, D)) + b_prod
    mu = eta / lam.clamp_min(eps)
    return mu, lam


def kalman_filter(v, c, lam_obs, a, q, lam0, mask=None, mu0=None,
                  mode: str = "sequential", eps: float = EPS, drift=None):
    """Dispatch between sequential reference, Blelloch scan, and Hillis-Steele scan."""
    if mode == "sequential":
        return kalman_filter_sequential(v, c, lam_obs, a, q, lam0, mask, mu0, eps, drift)
    if mode in ("parallel", "parallel_blelloch"):
        return kalman_filter_parallel(v, c, lam_obs, a, q, lam0, mask, mu0,
                                      prior_drift=drift, eps=eps, scan_algo="blelloch")
    if mode == "parallel_hs":
        return kalman_filter_parallel(v, c, lam_obs, a, q, lam0, mask, mu0,
                                      prior_drift=drift, eps=eps, scan_algo="hillis_steele")
    raise ValueError(f"unknown scan mode: {mode}")


# --------------------------------------------------------------------------
# state expansion: matrix-valued belief (preserved unchanged)
# --------------------------------------------------------------------------
def kalman_filter_matrix(v: torch.Tensor, c: torch.Tensor, lam_obs: torch.Tensor,
                         a: torch.Tensor, q: torch.Tensor, lam0: torch.Tensor,
                         mask: torch.Tensor | None = None,
                         mu0: torch.Tensor | None = None, eps: float = EPS):
    B, L, D = v.shape
    N = c.shape[-2] if c.dim() == 4 else c.shape[-1]
    if c.dim() == 3:
        c = c.unsqueeze(-1)

    phi = (c * c) * lam_obs.unsqueeze(-2)
    beta = c * lam_obs.unsqueeze(-2) * v.unsqueeze(-2)

    lam = lam0.view(1, N, D).expand(B, N, D).clone()
    mu = (torch.zeros(B, N, D, dtype=v.dtype, device=v.device)
          if mu0 is None else mu0.view(1, N, D).expand(B, N, D).clone())
    a2 = a * a

    mus, lams = [], []
    for k in range(L):
        ak = a[:, k].unsqueeze(-1)
        ak2 = a2[:, k].unsqueeze(-1)
        qk = q[:, k].unsqueeze(-1)

        lam_pred = lam / (ak2 + qk * lam).clamp_min(eps)
        lam_new = lam_pred + phi[:, k]
        mu_pred = ak * mu
        eta = lam_pred * mu_pred + beta[:, k]
        mu_new = eta / lam_new.clamp_min(eps)

        if mask is not None:
            m = mask[:, k].view(-1, 1, 1)
            mu_new = torch.where(m, mu_new, mu)
            lam_new = torch.where(m, lam_new, lam)
        mu, lam = mu_new, lam_new
        mus.append(mu)
        lams.append(lam)
    return torch.stack(mus, 1), torch.stack(lams, 1)
