"""LMMSE SEFDM detection and post-detection SINR (used for prediction and capacity)."""
import numpy as np


def gram(A):
    return np.conj(np.swapaxes(A, -1, -2)) @ A


def lmmse_detect(A_hat, y, N0):
    """A_hat (B,Q,N), y (B,Q,S). Returns bias-normalised soft symbols (B,N,S)."""
    G = gram(A_hat)
    N = G.shape[-1]
    R = G + N0 * np.eye(N)
    rhs = np.conj(np.swapaxes(A_hat, -1, -2)) @ y
    s = np.linalg.solve(R, rhs)
    bias = np.real(np.diagonal(np.linalg.solve(R, G), axis1=-2, axis2=-1))   # diag((G+N0 I)^-1 G)
    return s / np.maximum(bias, 1e-12)[..., None]


def lmmse_sinr(A, N0):
    """Per-stream post-LMMSE SINR for unit-energy symbols: 1/MMSE_k - 1. N0: scalar or (B,)."""
    G = gram(A)
    N = G.shape[-1]
    N0 = np.asarray(N0, float).reshape(-1)[:, None] if np.ndim(N0) else float(N0)
    inv = np.linalg.inv(G + np.asarray(N0)[..., None] * np.eye(N))
    mmse = np.real(np.diagonal(inv, axis1=-2, axis2=-1)) * N0
    return 1.0 / np.clip(mmse, 1e-15, 1.0) - 1.0
