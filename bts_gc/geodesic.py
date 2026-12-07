"""
Section II-B: Exact Isometric Givens Parallel Transport on Unit Hypersphere S^{r-1}
and Boundary-Orthogonal Covariance Safeguard P_{U_k^\\perp} (Eqs. 2-3).
"""

from typing import Dict, Optional, Tuple
import numpy as np


def sphere_log_map(mu: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Riemannian logarithmic map Log_{mu}(x) for unit vector mu (r,) and X (N, r)."""
    cos_theta = np.clip(X @ mu, -1.0 + 1e-7, 1.0 - 1e-7)
    theta = np.arccos(cos_theta)
    proj = X - cos_theta[:, None] * mu[None, :]
    sin_theta = np.linalg.norm(proj, axis=1)
    scale = np.where(sin_theta > 1e-6, theta / np.maximum(sin_theta, 1e-12), 1.0)
    return proj * scale[:, None]


def sphere_exp_map(mu: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Riemannian exponential map Exp_{mu}(v) for unit vector mu (r,) and tangent vectors V (N, r)."""
    V_tan = V - (V @ mu)[:, None] * mu[None, :]
    norm_v = np.linalg.norm(V_tan, axis=1, keepdims=True)
    res = np.cos(norm_v) * mu[None, :] + np.where(
        norm_v > 1e-7, np.sin(norm_v) / np.maximum(norm_v, 1e-12) * V_tan, V_tan
    )
    res /= np.linalg.norm(res, axis=1, keepdims=True) + 1e-12
    return res


def givens_transport_batch(u: np.ndarray, M: np.ndarray, V: np.ndarray) -> np.ndarray:
    """
    Exact isometric Givens parallel transport \\Gamma_{u -> M[i]} : T_u S^{r-1} -> T_{M[i]} S^{r-1} (Eq. 2):
        \\Gamma_{u -> m}(v) = v + ((c - 1) e - \\sqrt{1 - c^2} u)(e^T v),
    where c = u^T m \\in (-1, 1) and e = (m - c u) / ||m - c u||_2 \\in T_u S^{r-1}.
    Guarantees <M[i], out[i]> = 0 and ||out[i]||_2 = ||V[i]||_2 up to machine precision (~1e-15).
    """
    c = np.clip(M @ u, -1.0, 1.0)[:, None]
    diff = M - c * u[None, :]
    dn = np.linalg.norm(diff, axis=1, keepdims=True)
    safe = dn > 1e-9
    e = np.where(safe, diff / np.maximum(dn, 1e-12), 0.0)
    s = np.sqrt(np.maximum(0.0, 1.0 - c * c))
    ev = np.sum(e * V, axis=1, keepdims=True)
    out = V + ((c - 1.0) * e - s * u[None, :]) * ev
    return np.where(safe, out, V - np.sum(M * V, axis=1, keepdims=True) * M)


def parallel_transport_cov(mu_src: np.ndarray, mu_dst: np.ndarray, cov_src: np.ndarray) -> np.ndarray:
    """
    Exact isometric Givens parallel transport of a tangent covariance matrix cov_src
    from T_{mu_src} S^{r-1} to T_{mu_dst} S^{r-1}: \\Gamma \\Sigma \\Gamma^T (Eq. 2).
    """
    c = float(np.clip(np.dot(mu_src, mu_dst), -1.0 + 1e-7, 1.0 - 1e-7))
    if c > 1.0 - 1e-6:
        return cov_src.copy()
    raw_e = mu_dst - c * mu_src
    norm_e = np.linalg.norm(raw_e)
    if norm_e < 1e-7:
        return cov_src.copy()
    e = raw_e / norm_e
    s = np.sqrt(max(0.0, 1.0 - c * c))
    w = (c - 1.0) * e - s * mu_src
    ce = cov_src @ e
    ec = e @ cov_src
    ece = float(e @ ce)
    cov_dst = cov_src + np.outer(w, ec) + np.outer(ce, w) + ece * np.outer(w, w)
    P_tan = np.eye(len(mu_dst)) - np.outer(mu_dst, mu_dst)
    cov_dst = P_tan @ (0.5 * (cov_dst + cov_dst.T)) @ P_tan
    return cov_dst


def build_geodesic_covariances(
    X_sph: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    head_min_count: int = 30,
    top_k_donors: int = 3,
    top_m_rivals: Optional[int] = None,
    tau_shrink: float = 25.0,
    orthogonal_proj: bool = True,
    eps: float = 2e-4,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Computes closed-form extrinsic Frechet (chordal) prototypes \\mu_k and calibrated
    tangent covariances \\tilde{\\Sigma}_k with boundary-orthogonal safeguard P_{U_k^\\perp} (Eq. 3).
    """
    X64 = X_sph.astype(np.float64)
    d = X64.shape[1]
    prototypes = np.zeros((n_classes, d), dtype=np.float64)
    emp_covs = np.zeros((n_classes, d, d), dtype=np.float64)
    counts = np.zeros(n_classes, dtype=np.int64)

    for k in range(n_classes):
        Xk = X64[y == k]
        counts[k] = len(Xk)
        mean_k = Xk.mean(axis=0)
        prototypes[k] = mean_k / (np.linalg.norm(mean_k) + 1e-12)
        if len(Xk) > 1:
            Vk = sphere_log_map(prototypes[k], Xk)
            raw_c = (Vk.T @ Vk) / max(len(Xk) - 1, 1)
            P_tk = np.eye(d) - np.outer(prototypes[k], prototypes[k])
            tr_c = np.trace(raw_c) / max(1, d - 1)
            emp_covs[k] = 0.70 * raw_c + 0.30 * tr_c * P_tk

    head_classes = [k for k in range(n_classes) if counts[k] >= head_min_count]
    if not head_classes:
        head_classes = list(np.argsort(counts)[::-1][: max(1, n_classes // 2)])

    final_covs = np.zeros((n_classes, d, d), dtype=np.float64)
    leakage_ratios_before = []
    leakage_ratios_after = []

    for k in range(n_classes):
        mu_k = prototypes[k]
        P_tan_k = np.eye(d) - np.outer(mu_k, mu_k)

        cand_heads = [h for h in head_classes if h != k] or head_classes
        sims = np.array([np.dot(mu_k, prototypes[h]) for h in cand_heads])
        top_idx = np.argsort(sims)[::-1][: min(top_k_donors, len(cand_heads))]
        weights = np.exp(2.0 * sims[top_idx])
        weights /= weights.sum() + 1e-12

        cov_trans = np.zeros((d, d), dtype=np.float64)
        for w_h, idx_h in zip(weights, top_idx):
            h = cand_heads[idx_h]
            cov_trans += w_h * parallel_transport_cov(prototypes[h], mu_k, emp_covs[h])

        m_rivals = (n_classes - 1) if top_m_rivals is None else top_m_rivals
        other_cls = [r for r in range(n_classes) if r != k]
        rival_sims = np.array([np.dot(mu_k, prototypes[r]) for r in other_cls])
        rival_idx = np.argsort(rival_sims)[::-1][: min(m_rivals, len(other_cls))]
        rival_vecs = []
        for r_i in rival_idx:
            r = other_cls[r_i]
            v_kr = sphere_log_map(mu_k, prototypes[r][None, :])[0]
            nv = np.linalg.norm(v_kr)
            if nv > 1e-7:
                rival_vecs.append(v_kr / nv)

        if rival_vecs:
            M_mat = np.stack(rival_vecs, axis=1)
            U_k, s_u, _ = np.linalg.svd(M_mat, full_matrices=False)
            U_k = U_k[:, s_u > 1e-6]
            tot_tr = float(np.trace(cov_trans)) + 1e-12
            bnd_tr_before = float(np.trace(U_k.T @ cov_trans @ U_k))
            if counts[k] < head_min_count:
                leakage_ratios_before.append(bnd_tr_before / tot_tr * 100.0)

            if orthogonal_proj:
                P_orth = P_tan_k - (U_k @ U_k.T)
                cov_trans = P_orth @ cov_trans @ P_orth
                new_tr = float(np.trace(cov_trans)) + 1e-12
                cov_trans = cov_trans * (tot_tr / new_tr)

            if counts[k] < head_min_count:
                bnd_tr_after = float(np.trace(U_k.T @ cov_trans @ U_k))
                leakage_ratios_after.append(bnd_tr_after / (float(np.trace(cov_trans)) + 1e-12) * 100.0)

        alpha_k = float(tau_shrink / (counts[k] + tau_shrink))
        cov_k = (1.0 - alpha_k) * emp_covs[k] + alpha_k * cov_trans + eps * P_tan_k
        final_covs[k] = 0.5 * (cov_k + cov_k.T)

    diag = {
        "tail_boundary_energy_before_pct": float(np.mean(leakage_ratios_before)) if leakage_ratios_before else 0.0,
        "tail_boundary_energy_after_pct": float(np.mean(leakage_ratios_after)) if leakage_ratios_after else 0.0,
    }
    return prototypes.astype(np.float32), final_covs.astype(np.float32), diag
