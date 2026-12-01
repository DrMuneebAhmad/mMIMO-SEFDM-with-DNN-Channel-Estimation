"""Downlink multi-user massive MIMO with zero-forcing beamforming (paper Section II, eq. 2).

TDD: the BS estimates the K x M channel from orthogonal uplink pilots (reciprocity) and builds the ZF
precoder from the estimate. Each user is single-antenna; channel entries are i.i.d. Nakagami-m with
uniform phase. The module reports the per-user post-ZF SINR (array gain, channel hardening, and the
residual inter-user interference caused by CSI errors) for one subcarrier.
"""
import numpy as np
from .channel import nakagami_taps


def zf_sinr(M, K, snr_db, ul_snr_db, trials, rng, m=0.5):
    """Returns per-user SINR samples (trials*K) and the effective gains |g_k w_k|^2."""
    g = nakagami_taps(rng, trials * K, m, np.ones(M)).reshape(trials, K, M)
    if ul_snr_db is None:
        g_hat = g
    else:
        # LS from K orthogonal pilot symbols of length K: error variance 1 / (K * uplink SNR)
        var = 1.0 / (K * 10 ** (ul_snr_db / 10))
        e = (rng.standard_normal(g.shape) + 1j * rng.standard_normal(g.shape)) * np.sqrt(var / 2)
        g_hat = g + e
    gh = np.conj(np.swapaxes(g_hat, 1, 2))                       # (T,M,K)
    W = gh @ np.linalg.inv(g_hat @ gh)                            # ZF precoder
    W /= np.linalg.norm(W, axis=1, keepdims=True)                 # unit-norm beam per user
    P = 10 ** (snr_db / 10)                                       # total power / noise power
    R = g @ W                                                     # (T,K,K): user k receives R[k,j] from stream j
    pw = np.abs(R) ** 2 * P / K
    sig = np.diagonal(pw, axis1=1, axis2=2)
    interf = pw.sum(2) - sig
    return (sig / (interf + 1.0)).reshape(-1), (np.abs(np.diagonal(R, axis1=1, axis2=2)) ** 2).reshape(-1)
