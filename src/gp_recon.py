"""
Physics-aware Gaussian-process reconstructors and a wind-matched Bayesian POD (version-1 add-on).

All three are given what the PI-VCNN is given: the readings, the site indices and each map's
measured wind. None sees test fields or the true noise level.

    AnisoKriging   Matern-3/2 of a wind-aligned anisotropic distance (length l_par along the map's
                   wind, l_perp across it); variance, both lengths and nugget by restricted maximum
                   likelihood pooled over the maps of a deployment; per-map constant offset by GLS.
    GreenGP        Gaussian prior whose covariance is the ADR physics itself: a source anomaly with a
                   Gaussian spatial correlation (width sqrt(2) x the source width) pushed through the
                   open-boundary Green's operator of each map's wind, C = G Sigma_s G^T. Variance and
                   nugget by REML; per-map constant offset by GLS.
    WindPOD        Bayesian POD whose prior is built from the k training maps with the nearest wind
                   vector to the test map's wind (a classical reconstructor that uses the wind).

Every class returns the posterior mean and the posterior standard deviation of the noise-free
field, so the calibration of its uncertainty can be checked (calibration.py).
"""
from __future__ import annotations

import numpy as np
from scipy import fft as sfft
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize

from pde_solver import Grid, green_kernel
from reconstructors import _xy, matern32

N_GRID = 64
H = 10.0 / N_GRID
SOURCE_WIDTH = 0.3


# ------------------------------------------------------------------------------------------------
# shared: REML and prediction for a GP with a per-map constant offset, covariance by map group
# ------------------------------------------------------------------------------------------------
def _reml_nll(Sig, Ys):
    """Sig (G, p, p) covariances, Ys list of (p, m_g) anomalies -> restricted negative log likelihood."""
    try:
        L = np.linalg.cholesky(Sig)
    except np.linalg.LinAlgError:
        return 1e30
    p = Sig.shape[1]
    one = np.ones(p)
    tot = 0.0
    for g, Y in enumerate(Ys):
        if Y.shape[1] == 0:
            continue
        w1 = np.linalg.solve(L[g], one)
        Z = np.linalg.solve(L[g], Y)
        s1 = w1 @ w1
        c = w1 @ Z
        quad = (Z**2).sum(0) - c**2 / s1
        tot += 0.5 * (quad.sum() + Y.shape[1] * (2 * np.log(np.diag(L[g])).sum() + np.log(s1)))
    return tot


def _gls_predict(Sig, CgS, cdiag, Y):
    """GP posterior with a constant offset (universal kriging).
    Sig (p, p) covariance of the readings, CgS (N, p) field-reading covariance, cdiag (N,) prior
    field variance, Y (p, m) anomalies -> mean anomaly (N, m), sd (N,)."""
    p = Sig.shape[0]
    Si = np.linalg.inv(Sig)
    one = np.ones(p)
    Si1 = Si @ one
    s1 = one @ Si1
    mhat = (Si1 @ Y) / s1                                     # (m,)
    W = CgS @ Si                                              # (N, p)
    mean = mhat[None] + W @ (Y - mhat[None])
    var = cdiag - (W * CgS).sum(1) + (1 - W @ one) ** 2 / s1
    return mean, np.sqrt(np.clip(var, 1e-12 * max(float(cdiag.max()), 1e-30), None))


# ------------------------------------------------------------------------------------------------
# anisotropic, wind-aligned kriging
# ------------------------------------------------------------------------------------------------
class AnisoKriging:
    def __init__(self, S, Y, winds, mu, h=H, n_grid=N_GRID):
        self.S, self.h, self.n_grid, self.mu = np.asarray(S), h, n_grid, np.asarray(mu)
        Ya = Y - self.mu[self.S, None]
        ang = np.round(np.degrees(np.arctan2(winds[:, 1], winds[:, 0])), 2)
        self.keys, self.grp = np.unique(ang, return_inverse=True)
        self.u = np.stack([np.cos(np.radians(self.keys)), np.sin(np.radians(self.keys))], 1)
        self.Xs = _xy(self.S, h, n_grid)
        self.D = self.Xs[:, None] - self.Xs[None]                 # (p, p, 2)
        self.params = self.fit(Ya)

    @staticmethod
    def _deff(D, u, lpar, lperp):
        dpar = D[..., 0] * u[0] + D[..., 1] * u[1]
        dperp = D[..., 0] * u[1] - D[..., 1] * u[0]
        return np.sqrt((dpar / lpar) ** 2 + (dperp / lperp) ** 2)

    def _sig(self, th):
        tau2, lpar, lperp, eta2 = th
        p = len(self.S)
        return np.stack([tau2 * matern32(self._deff(self.D, u, lpar, lperp), 1.0) + eta2 * np.eye(p)
                         for u in self.u])

    def fit(self, Ya):
        Ys = [Ya[:, self.grp == g] for g in range(len(self.keys))]
        v0 = float(np.var(Ya, axis=0).mean()) + 1e-12
        h = self.h
        best = None
        for lpar0, lperp0 in ((10 * h, 3 * h), (25 * h, 6 * h), (10 * h, 10 * h)):
            res = minimize(lambda t: _reml_nll(self._sig(np.exp(t)), Ys),
                           np.log([v0, lpar0, lperp0, 0.05 * v0]), method="L-BFGS-B",
                           bounds=[(np.log(v0) - 8, np.log(v0) + 5),
                                   (np.log(0.3 * h), np.log(3 * self.n_grid * h)),
                                   (np.log(0.3 * h), np.log(3 * self.n_grid * h)),
                                   (np.log(v0) - 9, np.log(v0) + 2)])
            if best is None or res.fun < best.fun:
                best = res
        return tuple(np.exp(best.x))

    def predict(self, Y):
        tau2, lpar, lperp, eta2 = self.params
        Ya = Y - self.mu[self.S, None]
        N, m = self.n_grid**2, Y.shape[1]
        Xg = _xy(np.arange(N), self.h, self.n_grid)
        Dg = Xg[:, None] - self.Xs[None]                         # (N, p, 2)
        Sig = self._sig(self.params)
        mean, sd = np.empty((N, m)), np.empty((N, m))
        for g, u in enumerate(self.u):
            sel = self.grp == g
            CgS = tau2 * matern32(self._deff(Dg, u, lpar, lperp), 1.0)
            mg, sg = _gls_predict(Sig[g], CgS, np.full(N, tau2), Ya[:, sel])
            mean[:, sel], sd[:, sel] = mg, sg[:, None]
        return self.mu[:, None] + mean, sd


# ------------------------------------------------------------------------------------------------
# Green's-function prior
# ------------------------------------------------------------------------------------------------
class GreenCovariance:
    """Unit covariance C = G Sigma_s G^T of concentration under one wind, for every cell against a
    set of columns (candidate sensor cells). G is the cell-averaged open-boundary Green's operator of
    pde_solver (sources in the city only); Sigma_s is a normalised Gaussian blur of width
    sqrt(2) * SOURCE_WIDTH (a source anomaly made of Gaussian blobs)."""

    def __init__(self, cols, kappa, lam, grid: Grid = Grid(), src_width=SOURCE_WIDTH, exact_diag=False):
        self.cols, self.kappa, self.lam, self.grid = np.asarray(cols), kappa, lam, grid
        self.exact_diag = exact_diag
        n = grid.n
        self.sig = np.sqrt(2.0) * src_width / grid.h               # blur width in cells
        ci, cj = np.divmod(self.cols, n)
        si, sj = np.divmod(np.arange(n * n), n)
        self.row_idx = (((ci[:, None] - si[None]) % (2 * n)) * (2 * n) + (cj[:, None] - sj[None]) % (2 * n))
        city = np.zeros((2 * n, 2 * n))
        city[:n, :n] = 1.0
        self.city_hat = sfft.rfft2(city)
        self._cache: dict = {}

    def get(self, vx, vy):
        key = (round(vx, 6), round(vy, 6))
        if key in self._cache:
            return self._cache[key]
        n, h = self.grid.n, self.grid.h
        K = green_kernel(self.grid, vx, vy, self.kappa, self.lam)         # (2n, 2n), FFT order
        Khat = sfft.rfft2(K)
        # rows of G at the columns, blurred: R_c = Sigma_s G[c, :]^T  (as n x n images over sources)
        R = (h * h) * K.ravel()[self.row_idx].reshape(-1, n, n)
        R = gaussian_filter(R, sigma=(0, self.sig, self.sig), mode="constant", truncate=4.0)
        # C[:, c] = G R_c (linear convolution with the kernel, restricted to the city)
        P = np.zeros((len(self.cols), 2 * n, 2 * n))
        P[:, :n, :n] = R
        C = sfft.irfft2(sfft.rfft2(P, axes=(1, 2)) * Khat[None], s=(2 * n, 2 * n), axes=(1, 2))[:, :n, :n]
        CgC = (h * h) * C.reshape(len(self.cols), -1).T                    # (N, ncols)
        if self.exact_diag:
            cdiag = self._diag_exact(K)
        else:
            # approximate prior variance (blur not truncated at the city edge; up to ~8% high there):
            # h^4 sum_{s in city} K(a - s) (Sigma_s * K)(a - s)
            Kb = gaussian_filter(K, sigma=self.sig, mode="wrap", truncate=4.0)
            d = sfft.irfft2(sfft.rfft2(K * Kb) * self.city_hat, s=(2 * n, 2 * n))[:n, :n]
            cdiag = (h**4) * d.ravel()
        out = (CgC.astype(np.float32), cdiag)
        self._cache[key] = out
        return out

    def _diag_exact(self, K, chunk=512):
        """diag(G Sigma_s G^T) for every cell: each row of G (sources in the city only), blurred."""
        n, h = self.grid.n, self.grid.h
        N = n * n
        if not hasattr(self, "_idx_all"):
            ai, aj = np.divmod(np.arange(N), n)
            self._idx_all = (((ai[:, None] - ai[None]) % (2 * n)) * (2 * n)
                             + (aj[:, None] - aj[None]) % (2 * n)).astype(np.int32)
        Kf = K.ravel().astype(np.float32)
        out = np.empty(N)
        for a0 in range(0, N, chunk):
            Grow = (h * h) * Kf[self._idx_all[a0:a0 + chunk]]
            Gb = gaussian_filter(Grow.reshape(-1, n, n), sigma=(0, self.sig, self.sig), mode="constant",
                                 truncate=4.0).reshape(len(Grow), -1)
            out[a0:a0 + chunk] = (Grow.astype(float) * Gb).sum(1)
        return out

    def clear(self):
        self._cache.clear()


class GreenGP:
    def __init__(self, S, Y, winds, mu, gcov: GreenCovariance):
        self.S, self.mu, self.gc = np.asarray(S), np.asarray(mu), gcov
        pos = {c: k for k, c in enumerate(gcov.cols)}
        self.pos = np.array([pos[s] for s in self.S])
        Ya = Y - self.mu[self.S, None]
        w = np.round(winds, 6)
        self.keys, self.grp = np.unique(w, axis=0, return_inverse=True)
        self.grp = self.grp.ravel()
        self.Cs = [gcov.get(*k) for k in self.keys]
        self.Kss = np.stack([C[self.S][:, self.pos].astype(float) for C, _ in self.Cs])   # (G, p, p) unit cov.
        self.Kss = 0.5 * (self.Kss + self.Kss.transpose(0, 2, 1))
        self.params = self.fit(Ya)

    def fit(self, Ya):
        Ys = [Ya[:, self.grp == g] for g in range(len(self.keys))]
        v0 = float(np.var(Ya, axis=0).mean()) + 1e-12
        k0 = float(np.mean([np.diag(K).mean() for K in self.Kss]))
        p = len(self.S)
        I = np.eye(p)
        best = None
        for f in (0.01, 0.1):
            res = minimize(lambda t: _reml_nll(np.exp(t[0]) * self.Kss + np.exp(t[1]) * I, Ys),
                           np.log([v0 / k0, f * v0]), method="L-BFGS-B",
                           bounds=[(np.log(v0 / k0) - 10, np.log(v0 / k0) + 10),
                                   (np.log(v0) - 9, np.log(v0) + 2)])
            if best is None or res.fun < best.fun:
                best = res
        return tuple(np.exp(best.x))

    def predict(self, Y):
        tau2, eta2 = self.params
        Ya = Y - self.mu[self.S, None]
        N, m, p = self.mu.size, Y.shape[1], len(self.S)
        mean, sd = np.empty((N, m)), np.empty((N, m))
        for g, (C, cdiag) in enumerate(self.Cs):
            sel = self.grp == g
            Sig = tau2 * self.Kss[g] + eta2 * np.eye(p)
            mg, sg = _gls_predict(Sig, tau2 * C[:, self.pos].astype(float), tau2 * cdiag, Ya[:, sel])
            mean[:, sel], sd[:, sel] = mg, sg[:, None]
        return self.mu[:, None] + mean, sd


# ------------------------------------------------------------------------------------------------
# wind-matched Bayesian POD
# ------------------------------------------------------------------------------------------------
class WindPOD:
    """Local POD priors from the k training maps whose wind vector is nearest each test wind."""

    def __init__(self, Xtr, Wtr, k=300, r=200):
        self.X, self.W, self.k, self.r = Xtr, np.asarray(Wtr, float), k, r
        self._cache: dict = {}

    def prior(self, w):
        key = (round(float(w[0]), 6), round(float(w[1]), 6))
        if key not in self._cache:
            d = np.hypot(*(self.W - np.asarray(w)[None]).T)
            idx = np.argsort(d, kind="stable")[: self.k]
            Xl = self.X[:, idx]
            mu = Xl.mean(1)
            Xc = Xl - mu[:, None]
            ev, V = np.linalg.eigh(Xc.T @ Xc)                       # Gram trick: k x k
            o = np.argsort(ev)[::-1][: self.r]
            ev, V = np.clip(ev[o], 0, None), V[:, o]
            keep = ev > 1e-10 * ev[0]
            ev, V = ev[keep], V[:, keep]
            Psi = Xc @ V / np.sqrt(ev)[None]
            lam = ev / (self.k - 1)
            B = Psi * np.sqrt(lam)[None]                            # (N, r) = Psi Lam^{1/2}
            self._cache[key] = (mu, B.astype(np.float32), float(d[idx].max()))
        return self._cache[key]

    def clear(self):
        self._cache.clear()

    def predict(self, S, Y, winds, s2, with_sd=False):
        S = np.asarray(S)
        N, m = self.X.shape[0], Y.shape[1]
        keys, grp = np.unique(np.round(winds, 6), axis=0, return_inverse=True)
        grp = grp.ravel()
        mean = np.empty((N, m))
        sd = np.empty((N, m)) if with_sd else None
        for g, w in enumerate(keys):
            sel = grp == g
            mu, B, _ = self.prior(w)
            B = B.astype(float)
            A = B[S]                                                # (p, r)
            C = A @ A.T + s2 * np.eye(len(S))
            Ci = np.linalg.inv(C)
            M = B @ A.T                                             # (N, p)
            mean[:, sel] = mu[:, None] + M @ (Ci @ (Y[:, sel] - mu[S, None]))
            if with_sd:
                var = (B**2).sum(1) - ((M @ Ci) * M).sum(1)
                sd[:, sel] = np.sqrt(np.clip(var, 1e-12, None))[:, None]
        return mean, sd


# ------------------------------------------------------------------------------------------------
# posterior sd of the existing linear reconstructors
# ------------------------------------------------------------------------------------------------
def bayes_sd(rec):
    """Posterior sd of the noise-free field for reconstructors.BayesRecon (prior alpha Lam, noise s2)."""
    pr, a = rec.prior, rec.alpha
    B = pr.Psi * np.sqrt(pr.lam)[None]                              # (N, r)
    A = rec.A                                                       # (p, r)
    C = a * A @ A.T + rec.s2 * np.eye(len(rec.S))
    M = a * (B @ A.T)                                               # (N, p)
    var = a * (B**2).sum(1) - ((M @ np.linalg.inv(C)) * M).sum(1)
    return np.sqrt(np.clip(var, 1e-12, None))


def kriging_sd(kr):
    """Posterior sd (universal kriging, constant mean) for reconstructors.KrigingRecon."""
    one = np.ones(len(kr.S))
    W = kr.Kgs @ kr.Kinv
    s1 = one @ kr.Kinv @ one
    var = kr.tau2 - (W * kr.Kgs).sum(1) + (1 - W @ one) ** 2 / s1
    return np.sqrt(np.clip(var, 1e-12 * kr.tau2, None))
