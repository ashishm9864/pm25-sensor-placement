"""
Calibration of Gaussian posterior predictions (version-1 add-on).

For a posterior mean x_hat and sd s of the noise-free field, against the truth x:
    cov90, cov50   fraction of cells x maps inside the central 90% / 50% interval
    brier          mean squared error of the exceedance probability P(x > t) = 1 - Phi((t - x_hat)/s)
    brier_ref      the same for the climatological probability `base` (no information)
    ece            expected calibration error of P(x > t) over 10 equal-width probability bins
The bin sums are returned too, so reliability diagrams can be pooled over replicates.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

Z90, Z50 = 1.6448536269514722, 0.6744897501960817
NBINS = 10


def calib_metrics(X, Xh, sd, t, base):
    sd = np.broadcast_to(sd, X.shape)
    sd = np.maximum(sd, 1e-12)
    z = np.abs(X - Xh) / sd
    P = 1.0 - ndtr((t - Xh) / sd)
    O = (X > t).astype(float)
    b = np.minimum((P * NBINS).astype(int), NBINS - 1).ravel()
    n_bin = np.bincount(b, minlength=NBINS).astype(float)
    p_bin = np.bincount(b, weights=P.ravel(), minlength=NBINS)
    o_bin = np.bincount(b, weights=O.ravel(), minlength=NBINS)
    n = float(X.size)
    out = dict(cov90=float((z <= Z90).mean()), cov50=float((z <= Z50).mean()),
               brier=float(((P - O) ** 2).mean()), brier_ref=float(((base - O) ** 2).mean()),
               ece=float(np.abs(p_bin - o_bin).sum() / n), exceed_rate=float(O.mean()),
               mean_sd=float(sd.mean()))
    for k in range(NBINS):
        out[f"n{k}"], out[f"p{k}"], out[f"o{k}"] = n_bin[k], p_bin[k], o_bin[k]
    return out
