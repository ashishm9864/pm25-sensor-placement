"""
Reconstructors: readings at sites S -> full 64 x 64 map.

Every reconstructor gets only: the site indices, the readings, the training maps (for those that
learn from them) and, for the wind-aware network, the measured wind. None sees test fields or
the true noise level.

    LSRecon          gappy POD least squares on the first p modes
    BayesRecon       Bayesian POD posterior mean; noise variance and prior scale chosen by
                     empirical Bayes (type-II maximum likelihood) on the readings alone
    KrigingRecon     ordinary kriging, Matern-3/2, hyperparameters by restricted maximum likelihood
                     on the readings alone, pooled over the maps of one deployment
    VCNN             Voronoi-tessellation CNN (Fukami et al. 2021, Nat. Mach. Intell. 3, 945)
    PI-VCNN          VCNN + wind channels + steady ADR residual penalty during training
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from placements import PODPrior

N_GRID = 64


# ------------------------------------------------------------------------------------------------
# linear POD estimators
# ------------------------------------------------------------------------------------------------
class LSRecon:
    """Least squares on the first r POD patterns (r = p by default, a square system; r < p is the
    better-conditioned variant used as a fairer baseline)."""
    def __init__(self, prior: PODPrior, S, r: int | None = None):
        self.mu, self.S = prior.mu, np.asarray(S)
        p = len(S) if r is None else int(r)
        self.Psi = prior.Psi[:, :p]
        self.pinv = np.linalg.pinv(self.Psi[self.S])

    def __call__(self, Y):
        return self.mu[:, None] + self.Psi @ (self.pinv @ (Y - self.mu[self.S, None]))


class BayesRecon:
    """x_hat = mu + Psi Lam' A^T (A Lam' A^T + s2 I)^-1 (y - mu_S), Lam' = alpha Lam.

    alpha and s2 are set by maximising the Gaussian marginal likelihood of the readings
    (empirical Bayes); pass them explicitly to use fixed values instead."""

    def __init__(self, prior: PODPrior, S, Y=None, alpha=None, s2=None):
        self.prior, self.S = prior, np.asarray(S)
        self.A = prior.Psi[self.S] * np.sqrt(prior.lam)        # (p, r): rows a_j^T
        if alpha is None or s2 is None:
            alpha, s2 = self.empirical_bayes(Y)
        self.alpha, self.s2 = alpha, s2
        C = alpha * self.A @ self.A.T + s2 * np.eye(len(S))
        self.K = (prior.Psi * (alpha * np.sqrt(prior.lam))) @ np.linalg.solve(C, self.A).T   # (N, p)

    def empirical_bayes(self, Y):
        R = Y - self.prior.mu[self.S, None]
        p, m = R.shape
        AAt = self.A @ self.A.T
        ev, V = np.linalg.eigh(AAt)
        ev = np.clip(ev, 0, None)
        z2 = ((V.T @ R) ** 2).sum(1)                            # per eigen-direction energy

        def nll(th):
            a, s2 = np.exp(th)
            d = a * ev + s2
            return 0.5 * (m * np.log(d).sum() + (z2 / d).sum())

        scale = float((R**2).mean())
        best = None
        for a0 in (0.3, 1.0, 3.0):
            for f in (1e-3, 1e-2, 1e-1):
                res = minimize(nll, np.log([a0, f * scale]), method="L-BFGS-B",
                               bounds=[(-12, 12), (np.log(scale) - 25, np.log(scale) + 5)])
                if best is None or res.fun < best.fun:
                    best = res
        return tuple(np.exp(best.x))

    def __call__(self, Y):
        return self.prior.mu[:, None] + self.K @ (Y - self.prior.mu[self.S, None])


# ------------------------------------------------------------------------------------------------
# kriging
# ------------------------------------------------------------------------------------------------
def _xy(idx, h, n_grid=N_GRID):
    i, j = np.divmod(np.asarray(idx), n_grid)
    return np.stack([(i + 0.5) * h, (j + 0.5) * h], 1)


def matern32(d, ell):
    a = np.sqrt(3.0) * d / ell
    return (1 + a) * np.exp(-a)


class KrigingRecon:
    """Ordinary kriging of anomalies about the training-mean map mu (the climatology that the POD
    methods also use), with a Matern-3/2 covariance (variance tau2, length ell, nugget eta2). Each
    map has its own unknown constant offset (estimated by GLS); the three hyperparameters are shared
    by all maps of a deployment and fitted by restricted maximum likelihood on the readings alone.
    Far from every sensor the estimate reverts to mu plus the map's offset."""

    def __init__(self, S, Y, h=10.0 / 64, n_grid=N_GRID, mu=None):
        self.S, self.h, self.n_grid = np.asarray(S), h, n_grid
        self.mu = np.zeros(n_grid * n_grid) if mu is None else np.asarray(mu)
        Y = Y - self.mu[self.S, None]
        self.Xs = _xy(self.S, h, n_grid)
        self.D = np.linalg.norm(self.Xs[:, None] - self.Xs[None], axis=-1)
        self.tau2, self.ell, self.eta2 = self.fit(Y)
        Kss = self.tau2 * matern32(self.D, self.ell) + self.eta2 * np.eye(len(S))
        self.Kinv = np.linalg.inv(Kss)
        one = np.ones(len(S))
        self.w1 = self.Kinv @ one / (one @ self.Kinv @ one)    # GLS weights for the mean
        Xg = _xy(np.arange(n_grid * n_grid), h, n_grid)
        Dg = np.linalg.norm(Xg[:, None] - self.Xs[None], axis=-1)
        self.Kgs = self.tau2 * matern32(Dg, self.ell)           # (N, p)

    def fit(self, Y):
        p, m = Y.shape
        one = np.ones(p)
        v0 = float(np.var(Y, axis=0).mean()) + 1e-12

        def nll(th):
            tau2, ell, eta2 = np.exp(th)
            K = tau2 * matern32(self.D, ell) + eta2 * np.eye(p)
            try:
                L = np.linalg.cholesky(K)
            except np.linalg.LinAlgError:
                return 1e30
            Ki1 = np.linalg.solve(L.T, np.linalg.solve(L, one))
            s1 = one @ Ki1
            mhat = (Ki1 @ Y) / s1                               # GLS mean of each map
            R = Y - mhat[None]
            Z = np.linalg.solve(L, R)
            logdet = 2 * np.log(np.diag(L)).sum()
            return 0.5 * ((Z**2).sum() + m * (logdet + np.log(s1)))

        best = None
        h = self.h                                               # length scales relative to the cell size
        for ell0 in (3 * h, 10 * h, 25 * h):
            for f in (0.01, 0.1):
                res = minimize(nll, np.log([v0, ell0, f * v0]), method="L-BFGS-B",
                               bounds=[(np.log(v0) - 8, np.log(v0) + 5),
                                       (np.log(0.3 * h), np.log(3 * self.n_grid * h)),   # up to 3 domain widths
                                       (np.log(v0) - 9, np.log(v0) + 2)])               # nugget >= 1e-4 v0
                if best is None or res.fun < best.fun:
                    best = res
        return tuple(np.exp(best.x))

    def __call__(self, Y):
        Y = Y - self.mu[self.S, None]
        mhat = self.w1 @ Y                                       # (m,)
        R = Y - mhat[None]
        return self.mu[:, None] + mhat[None] + self.Kgs @ (self.Kinv @ R)


# ------------------------------------------------------------------------------------------------
# Voronoi CNNs
# ------------------------------------------------------------------------------------------------
def voronoi_index(S):
    """Index (into S) of the nearest site for every grid cell: (N,) int."""
    i, j = np.divmod(np.arange(N_GRID * N_GRID), N_GRID)
    si, sj = np.divmod(np.asarray(S), N_GRID)
    d = (i[:, None] - si[None]) ** 2 + (j[:, None] - sj[None]) ** 2
    return np.argmin(d, 1)


def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


def build_unet(in_ch: int, widths=(8, 16, 64, 128)):
    torch, nn = _torch()

    def block(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GELU(), nn.Conv2d(b, b, 3, padding=1), nn.GELU())

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            w1, w2, w3, w4 = widths
            self.e1, self.e2, self.e3, self.b = block(in_ch, w1), block(w1, w2), block(w2, w3), block(w3, w4)
            self.pool = nn.MaxPool2d(2)
            self.u3, self.d3 = nn.ConvTranspose2d(w4, w3, 2, 2), block(2 * w3, w3)
            self.u2, self.d2 = nn.ConvTranspose2d(w3, w2, 2, 2), block(2 * w2, w2)
            self.u1, self.d1 = nn.ConvTranspose2d(w2, w1, 2, 2), block(2 * w1, w1)
            self.out = nn.Conv2d(w1, 1, 1)

        def forward(self, x):
            e1 = self.e1(x)
            e2 = self.e2(self.pool(e1))
            e3 = self.e3(self.pool(e2))
            b = self.b(self.pool(e3))
            d3 = self.d3(torch.cat([self.u3(b), e3], 1))
            d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
            d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
            return self.out(d1)

    return UNet()


def adr_residual(c, s, vx, vy, kappa, lam, h):
    """Finite-difference residual of v.grad c - kappa lap c + lam c - s on interior cells.
    c, s: (B, 1, n, n) with axis 2 = x (east), axis 3 = y (north); vx, vy: (B,)."""
    cx = (c[:, :, 2:, 1:-1] - c[:, :, :-2, 1:-1]) / (2 * h)
    cy = (c[:, :, 1:-1, 2:] - c[:, :, 1:-1, :-2]) / (2 * h)
    lap = (c[:, :, 2:, 1:-1] + c[:, :, :-2, 1:-1] + c[:, :, 1:-1, 2:] + c[:, :, 1:-1, :-2]
           - 4 * c[:, :, 1:-1, 1:-1]) / h**2
    vx = vx[:, None, None, None]
    vy = vy[:, None, None, None]
    return vx * cx + vy * cy - kappa * lap + lam * c[:, :, 1:-1, 1:-1] - s[:, :, 1:-1, 1:-1]


class VoronoiCNN:
    """Layout-agnostic Voronoi CNN. physics=True gives the PI-VCNN: two extra input channels with
    the measured wind and an ADR residual penalty (weight beta) on training maps. For the ablation the
    two parts can be switched separately: `wind` (input channels; defaults to `physics`) and
    `physics` (residual penalty)."""

    def __init__(self, physics=False, seed=0, widths=(8, 16, 64, 128), beta=0.1,
                 kappa=0.2, lam=1.0, h=10.0 / 64, wind_scale=10.0, wind=None):
        torch, _ = _torch()
        torch.manual_seed(seed)
        self.physics, self.seed, self.beta = physics, seed, beta
        self.wind = physics if wind is None else wind
        self.kappa, self.lam, self.h, self.ws = kappa, lam, h, wind_scale
        self.net = build_unet(4 if self.wind else 2, widths)
        self.n_params = sum(p.numel() for p in self.net.parameters())
        self.scale = 1.0

    def _inputs(self, Yfull, vidx, masks, winds):
        """Yfull (B, pmax) readings / scale, vidx (B, N) long, masks (B, N), winds (B, 2) km/h."""
        torch, _ = _torch()
        vor = torch.gather(Yfull, 1, vidx).view(-1, 1, N_GRID, N_GRID)
        chans = [vor, masks.view(-1, 1, N_GRID, N_GRID)]
        if self.wind:
            w = (winds / self.ws)[:, :, None, None].expand(-1, 2, N_GRID, N_GRID)
            chans.append(w)
        return torch.cat(chans, 1)

    def fit(self, X, winds, sources, rh, layouts, sensor_model, epochs=20, batch=32, lr=2e-3,
            rand_layout_frac=0.5, log=None):
        """X (N, m) training maps, winds (m, 2), sources (N, m), rh: humidity sample (season),
        layouts: list of site arrays (the deployments to be evaluated; any p). Half the training
        samples use a fresh random layout of a random budget instead."""
        torch, _ = _torch()
        rng = np.random.default_rng(self.seed)
        m = X.shape[1]
        self.scale = float(X.std())
        Xs = (X / self.scale).T.astype(np.float32)                 # (m, N)
        Ss = (sources / self.scale).T.astype(np.float32)
        budgets = sorted({len(S) for S in layouts})
        pmax = max(budgets)
        from placements import CAND
        pool = list(layouts)
        rand_pool = [rng.choice(CAND, size=budgets[k % len(budgets)], replace=False) for k in range(600)]
        cache = {}

        def prep(S):
            key = tuple(S)
            if key not in cache:
                mask = np.zeros(N_GRID * N_GRID, np.float32)
                mask[S] = 1
                cache[key] = (voronoi_index(S), mask)
            return cache[key]

        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        steps = epochs * (m // batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
        self.net.train()
        step = 0
        hist = []
        for ep in range(epochs):
            perm = rng.permutation(m)
            for b0 in range(0, m - batch + 1, batch):
                idx = perm[b0:b0 + batch]
                Yf = np.zeros((batch, pmax), np.float32)
                V = np.zeros((batch, N_GRID * N_GRID), np.int64)
                Mk = np.zeros((batch, N_GRID * N_GRID), np.float32)
                for q, j in enumerate(idx):
                    S = rand_pool[rng.integers(len(rand_pool))] if rng.random() < rand_layout_frac \
                        else pool[rng.integers(len(pool))]
                    units = sensor_model.draw_units(len(S), rng)
                    y = sensor_model.measure(X[S, j][:, None], np.array([rng.choice(rh)]), units, rng)[:, 0]
                    Yf[q, :len(S)] = y / self.scale
                    V[q], Mk[q] = prep(S)
                xin = self._inputs(torch.from_numpy(Yf), torch.from_numpy(V), torch.from_numpy(Mk),
                                   torch.from_numpy(winds[idx].astype(np.float32)))
                target = torch.from_numpy(Xs[idx]).view(-1, 1, N_GRID, N_GRID)
                out = self.net(xin)
                loss = ((out - target) ** 2).mean()
                if self.physics:
                    s = torch.from_numpy(Ss[idx]).view(-1, 1, N_GRID, N_GRID)
                    w = torch.from_numpy(winds[idx].astype(np.float32))
                    res = adr_residual(out, s, w[:, 0], w[:, 1], self.kappa, self.lam, self.h)
                    loss = loss + self.beta * (res**2).mean() / (s[:, :, 1:-1, 1:-1] ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                step += 1
            hist.append(float(loss.detach()))
            if log:
                log(f"epoch {ep + 1}/{epochs} loss {hist[-1]:.4f}")
        self.net.eval()
        return hist

    def __call__(self, S, Y, winds=None, chunk=256):
        """S sites, Y readings (p, m), winds (m, 2) -> maps (N, m)."""
        torch, _ = _torch()
        p, m = Y.shape
        vidx = torch.from_numpy(voronoi_index(S)).long()
        mask = np.zeros(N_GRID * N_GRID, np.float32)
        mask[S] = 1
        out = np.empty((N_GRID * N_GRID, m), np.float32)
        W = np.zeros((m, 2), np.float32) if winds is None else winds.astype(np.float32)
        with torch.no_grad():
            for a in range(0, m, chunk):
                b = min(m, a + chunk)
                Yt = torch.from_numpy((Y[:, a:b].T / self.scale).astype(np.float32))
                xin = self._inputs(Yt, vidx[None].expand(b - a, -1), torch.from_numpy(mask)[None].expand(b - a, -1),
                                   torch.from_numpy(W[a:b]))
                out[:, a:b] = self.net(xin).view(b - a, -1).numpy().T
        return out.astype(float) * self.scale
