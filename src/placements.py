"""
Sensor placement methods on a common candidate set.

All methods choose p sites from the same 1,024 candidate cells (every second cell of the 64 x 64
grid in each direction). Inputs are training maps only (columns of X, shape (N, m)); no method sees
test maps.

    qr          QR column pivoting on the first p POD modes (Manohar et al. 2018)
    tpgr        PySensors two-point greedy, noise-aware Bayesian (Klishin et al. 2023)
    aopt        greedy Bayesian A-optimal design (minimise posterior trace)
    grid        uniform sqrt(p) x sqrt(p) lattice, snapped to candidates
    random      uniform random candidates
    hybrid_f    round(f p) space-filling anchors (CVT), rest filled by A-optimal given the anchors
    gumbel      Gumbel-softmax (concrete) selector trained jointly with a linear decoder
    minimax     Algorithm 1: S <- S + argmin_i max_k Risk_k(S + i), risks from surrogate regimes

Risk of a site set S for the Bayesian linear estimator built on a nominal prior (mean mu0,
covariance Psi_r Lam Psi_r^T) under regime k with second moment about mu0 equal to U_k U_k^T:
    Risk_k(S) = ||(I - K C_S) U_k||_F^2 + sigma^2 ||K||_F^2 ,  K = Psi_r Lam A^T (A Lam A^T + s2 I)^-1,
A = Psi_r[S]. `risk_terms` evaluates this exactly; `minimax_greedy` uses rank-one (Schur) updates.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import qr as scipy_qr

N_GRID = 64
CAND = np.array([i * N_GRID + j for i in range(1, N_GRID, 2) for j in range(1, N_GRID, 2)])  # 1,024 cells


# ------------------------------------------------------------------------------------------------
# POD prior
# ------------------------------------------------------------------------------------------------
class PODPrior:
    """Mean, orthonormal modes and mode variances of training maps X (N, m)."""

    def __init__(self, X: np.ndarray, r: int = 256):
        self.mu = X.mean(1)
        U, s, _ = np.linalg.svd(X - self.mu[:, None], full_matrices=False)
        r = min(r, len(s))
        self.Psi = U[:, :r]
        self.lam = s[:r] ** 2 / (X.shape[1] - 1)          # mode variances
        self.total_var = float((s**2).sum() / (X.shape[1] - 1))

    def whitened_rows(self, idx):
        """a_j = Lam^{1/2} Psi[j]^T for sites idx: shape (r, len(idx))."""
        return np.sqrt(self.lam)[:, None] * self.Psi[idx].T


# ------------------------------------------------------------------------------------------------
# classical placements
# ------------------------------------------------------------------------------------------------
def qr_placement(prior: PODPrior, p: int, cand=CAND):
    _, _, piv = scipy_qr(prior.Psi[cand, :p].T, pivoting=True, mode="economic")
    return cand[piv[:p]]


def tpgr_placement(prior: PODPrior, p: int, sigma: float, cand=CAND, r: int = 64):
    from pysensors.optimizers import TPGR
    opt = TPGR(n_sensors=p, prior=np.sqrt(prior.lam[:r]), noise=sigma)
    opt.fit(prior.Psi[cand, :r], np.sqrt(prior.lam[:r]))
    return cand[np.asarray(opt.sensors_[:p])]


def grid_placement(p: int, cand=CAND, n_grid: int = N_GRID):
    k = int(round(np.sqrt(p)))
    assert k * k == p, "grid needs a square budget"
    centres = (np.arange(k) + 0.5) * n_grid / k - 0.5                     # in cell-index units
    ci, cj = np.divmod(cand, n_grid)
    out = []
    for a in centres:
        for b in centres:
            out.append(cand[np.argmin((ci - a) ** 2 + (cj - b) ** 2)])
    return np.array(out)


def random_placement(p: int, rng, cand=CAND):
    return rng.choice(cand, size=p, replace=False)


def cvt_anchors(k: int, cand=CAND, iters: int = 60, n_grid: int = N_GRID):
    """k space-filling sites: Lloyd iterations (centroidal Voronoi tessellation) on the candidate
    cells from a deterministic Halton start, snapped to distinct candidates."""
    if k == 0:
        return np.array([], int)

    def halton(n, b):
        out = np.zeros(n)
        for i in range(n):
            f, x, j = 1.0, 0.0, i + 1
            while j:
                f /= b
                x += f * (j % b)
                j //= b
            out[i] = x
        return out

    pts = np.stack([halton(k, 2), halton(k, 3)], 1) * n_grid - 0.5
    ci, cj = np.divmod(cand, n_grid)
    C = np.stack([ci, cj], 1).astype(float)
    for _ in range(iters):
        lab = np.argmin(((C[:, None, :] - pts[None]) ** 2).sum(-1), 1)
        for q in range(k):
            if np.any(lab == q):
                pts[q] = C[lab == q].mean(0)
    chosen = []
    for q in range(k):
        d = ((C - pts[q]) ** 2).sum(1)
        d[np.isin(cand, chosen)] = np.inf
        chosen.append(cand[np.argmin(d)])
    return np.array(chosen)


def aopt_greedy(prior: PODPrior, p: int, s2: float, cand=CAND, fixed=()):
    """Greedy Bayesian A-optimal design: each step adds the candidate that most reduces the trace
    of the posterior covariance of the POD coefficients, given the sites already chosen."""
    A = prior.whitened_rows(cand)                   # (r, n_c)
    r = A.shape[0]
    P = np.eye(r)                                   # posterior cov of whitened coefficients
    lam = prior.lam
    chosen = []

    def add(j):
        nonlocal P
        a = A[:, j]
        Pa = P @ a
        P = P - np.outer(Pa, Pa) / (s2 + a @ Pa)

    for f in fixed:
        j = int(np.where(cand == f)[0][0])
        add(j)
        chosen.append(j)
    while len(chosen) < p:
        PA = P @ A
        denom = s2 + (A * PA).sum(0)
        # reduction of tr(Lam^{1/2} P Lam^{1/2}) = ||Lam^{1/2} P a||^2 / (s2 + a P a)
        gain = ((np.sqrt(lam)[:, None] * PA) ** 2).sum(0) / denom
        gain[chosen] = -np.inf
        j = int(np.argmax(gain))
        add(j)
        chosen.append(j)
    return cand[np.array(chosen)]


def hybrid_placement(prior: PODPrior, p: int, frac: float, s2: float, cand=CAND, n_grid: int = N_GRID):
    k = int(round(frac * p))
    anchors = cvt_anchors(k, cand, n_grid=n_grid)
    return aopt_greedy(prior, p, s2, cand, fixed=anchors)


# ------------------------------------------------------------------------------------------------
# risk of the nominal Bayesian estimator under another regime
# ------------------------------------------------------------------------------------------------
def regime_moments(X_k: np.ndarray, mu0: np.ndarray):
    """U_k with U_k U_k^T = E[(x - mu0)(x - mu0)^T] estimated from regime-k maps; and the regime's
    own variance E||x - mu_k||^2 (denominator of the normalised error)."""
    m = X_k.shape[1]
    U = (X_k - mu0[:, None]) / np.sqrt(m)
    var_k = float(((X_k - X_k.mean(1, keepdims=True)) ** 2).sum() / m)
    return U, var_k


def risk_terms(prior: PODPrior, S, s2: float, U: np.ndarray):
    """Exact Risk_k(S) for the Bayesian estimator with the nominal prior: (fit term, noise term)."""
    A = prior.whitened_rows(np.asarray(S))           # (r, p)
    M = A.T @ A + s2 * np.eye(A.shape[1])
    W = np.sqrt(prior.lam)[:, None] * A              # Lam^{1/2} A  (r, p)
    L = np.linalg.solve(M, W.T).T                    # W M^-1       (r, p)
    G = L @ U[np.asarray(S)]                         # (r, m)
    B = prior.Psi.T @ U                              # (r, m)
    fit = float((U**2).sum() - 2 * (B * G).sum() + (G**2).sum())
    noise = float(s2 * (L**2).sum())
    return fit, noise


def minimax_greedy(prior: PODPrior, p: int, s2: float, regimes: list, cand=CAND, weights=None):
    """Algorithm 1 (greedy minimax robust placement).

    regimes: list of (U_k, var_k) from `regime_moments` on surrogate maps of each regime.
    Each step adds argmin_i max_k Risk_k(S + i) / var_k, using exact rank-one updates.
    Returns the sites and the per-step normalised worst-case risk.
    """
    lam_h = np.sqrt(prior.lam)
    Aall = prior.whitened_rows(cand)                  # (r, n_c): a_j
    Wall = lam_h[:, None] * Aall                       # w_j = Lam^{1/2} a_j
    nc = len(cand)
    K = len(regimes)
    Ucand = [U[cand] for U, _ in regimes]              # (n_c, m_k)
    Bk = [prior.Psi.T @ U for U, _ in regimes]         # (r, m_k)
    base = [float((U**2).sum()) for U, _ in regimes]
    var = np.array([v for _, v in regimes])
    # state for S
    chosen = []
    Q = np.zeros((0, 0))                               # M^-1
    W = np.zeros((Aall.shape[0], 0))
    A = np.zeros((Aall.shape[0], 0))
    Z = [np.zeros((0, U.shape[1])) for U, _ in regimes]   # M^-1 U[S]
    G = [np.zeros((Aall.shape[0], U.shape[1])) for U, _ in regimes]
    Lm = np.zeros((Aall.shape[0], 0))                  # W M^-1
    fitpart = np.array(base)                           # ||U||^2 - 2 tr(B^T G) + ||G||^2
    noisepart = 0.0                                    # ||W M^-1||_F^2
    trace = []
    for t in range(p):
        b = A.T @ Aall                                 # (t, n_c)
        q = Q @ b                                      # (t, n_c)
        s = s2 + (Aall * Aall).sum(0) - (b * q).sum(0)  # (n_c,)
        g = Wall - W @ q                               # (r, n_c)
        gg = (g * g).sum(0)
        dnoise = -2.0 / s * ((Lm.T @ g) * q).sum(0) + gg * ((q * q).sum(0) + 1.0) / s**2
        worst = np.full(nc, -np.inf)
        dfit_all = []
        for k in range(K):
            US = regimes[k][0][cand[chosen]] if chosen else np.zeros((0, regimes[k][0].shape[1]))
            d = Ucand[k] - q.T @ US                    # (n_c, m)
            proj = (G[k] - Bk[k]).T @ g                # (m, n_c)
            dfit = 2.0 / s * (proj.T * d).sum(1) + gg * (d * d).sum(1) / s**2
            dfit_all.append((d, dfit))
            risk = (fitpart[k] + dfit + s2 * (noisepart + dnoise)) / var[k]
            worst = np.maximum(worst, risk)
        worst[chosen] = np.inf
        j = int(np.argmin(worst))
        trace.append(float(worst[j]))
        # update state with candidate j
        bj, qj, sj, gj = b[:, j], q[:, j], s[j], g[:, j]
        Qn = np.zeros((t + 1, t + 1))
        Qn[:t, :t] = Q + np.outer(qj, qj) / sj
        Qn[:t, t] = Qn[t, :t] = -qj / sj
        Qn[t, t] = 1.0 / sj
        for k in range(K):
            d, dfit = dfit_all[k]
            G[k] = G[k] + np.outer(gj, d[j]) / sj
            fitpart[k] += dfit[j]
            Z[k] = np.vstack([Z[k] - np.outer(qj, d[j]) / sj, d[j][None] / sj])
        noisepart += dnoise[j]
        Lm = np.hstack([Lm - np.outer(gj, qj) / sj, gj[:, None] / sj])
        Q = Qn
        A = np.hstack([A, Aall[:, [j]]])
        W = np.hstack([W, Wall[:, [j]]])
        chosen.append(j)
    return cand[np.array(chosen)], np.array(trace)


# ------------------------------------------------------------------------------------------------
# Gumbel-softmax (concrete) selector with a linear decoder
# ------------------------------------------------------------------------------------------------
def gumbel_placement(X: np.ndarray, p: int, rel_noise: float, seed: int, cand=CAND, iters: int = 3000,
                     batch: int = 128, t0: float = 2.0, t1: float = 0.05, lr: float = 0.05):
    """Concrete-autoencoder placement (Abid et al. 2019): p softmax slots over the candidates with
    Gumbel noise and an annealed temperature, trained jointly with a linear decoder on training maps
    with multiplicative sensor noise. Returns distinct hard sites (argmax per slot, ties resolved
    by the next-highest logit)."""
    import torch
    torch.manual_seed(seed)
    Xt = torch.tensor(X.T, dtype=torch.float32)               # (m, N)
    mu = Xt.mean(0)
    Xc = Xt - mu
    scale = Xc.std()
    Xc = Xc / scale
    Xcand = Xt[:, torch.as_tensor(cand)] / scale
    nc, N = len(cand), X.shape[0]
    logits = torch.nn.Parameter(0.01 * torch.randn(p, nc))
    D = torch.nn.Parameter(torch.zeros(p, N))
    b = torch.nn.Parameter(torch.zeros(p))
    opt = torch.optim.Adam([logits, D, b], lr=lr)
    gen = torch.Generator().manual_seed(seed)
    for it in range(iters):
        tau = t0 * (t1 / t0) ** (it / (iters - 1))
        idx = torch.randint(0, Xt.shape[0], (batch,), generator=gen)
        gmb = -torch.log(-torch.log(torch.rand(p, nc, generator=gen).clamp_min(1e-10)))
        Wsel = torch.softmax((logits + gmb) / tau, dim=1)        # (p, nc)
        y = Xcand[idx] @ Wsel.T                                 # (batch, p)
        y = y * (1 + rel_noise * torch.randn(y.shape, generator=gen))
        rec = (y - b) @ D
        loss = ((rec - Xc[idx]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    order = torch.argsort(logits.detach(), dim=1, descending=True).numpy()
    chosen = []
    for k in range(p):
        for j in order[k]:
            if j not in chosen:
                chosen.append(int(j))
                break
    return cand[np.array(chosen)]
