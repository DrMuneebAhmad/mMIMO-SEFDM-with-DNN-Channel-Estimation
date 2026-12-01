"""Pilot-based channel estimators for one SEFDM pilot block.

Every estimator returns the L channel taps h (B,L): these are the Nakagami-m fading coefficients
of paper eq. (8), and for alpha < 1 the detector needs them (the response at the N subcarriers alone
does not determine the SEFDM effective matrix C_h F_alpha).

  Conventional LS (ICI-ignorant)  : per-subcarrier LS after SEFDM demodulation, Z_k / s_k, treating
                                    SEFDM as OFDM; reported in the frequency domain only (ls_freq)
  Conventional MMSE (W/O DL)      : classic frequency-domain LMMSE smoothing of that LS, which still
                                    ignores ICI and the coloured noise (paper's "W/O DL (MMSE)")
  Model-aware LS                  : time-domain LS using the exact SEFDM + CP model (ICI-aware)
  Model-aware LMMSE (linear bound): ICI-aware LMMSE with the true tap powers (best linear estimator)
  DNN (proposed)                  : see dnn.py
"""
import numpy as np
from .waveform import sefdm_matrix
from .channel import freq_basis, circ_apply


class PilotModel:
    def __init__(self, alpha, cfg):
        self.alpha, self.cfg = alpha, cfg
        N, Q = cfg.N, cfg.Q
        self.F = sefdm_matrix(alpha, N, Q)
        self.sp = np.exp(1j * np.pi * np.arange(N) ** 2 / N)          # constant-modulus chirp pilot
        self.xp = self.F @ self.sp
        self.D = freq_basis(alpha, N, Q, cfg.delays)                  # (N,L) response at subcarriers
        self.Xp = np.stack([np.roll(self.xp, d) for d in cfg.delays], 1)   # y_p = X_p h + n
        self.pdp = cfg.pdp()

    def receive(self, h, N0, rng=None, noise=None):
        """Noisy received pilot block (B,Q). Pass unit-variance complex `noise` to reuse samples."""
        B = h.shape[0]
        y = circ_apply(h, np.broadcast_to(self.xp, (B, self.cfg.Q)), self.cfg.delays)
        n = noise if noise is not None else \
            (rng.standard_normal((B, self.cfg.Q)) + 1j * rng.standard_normal((B, self.cfg.Q))) / np.sqrt(2)
        N0 = np.broadcast_to(np.asarray(N0, float), (B,))
        return y + np.sqrt(N0)[:, None] * n

    def true_H(self, h):
        return h @ self.D.T

    def _per_n0(self, data, N0, fn):
        """Apply fn(data_subset, N0_value) per distinct noise level; returns taps (B,L)."""
        N0 = np.broadcast_to(np.asarray(N0, float), (data.shape[0],))
        out = np.empty((data.shape[0], len(self.cfg.delays)), complex)
        for v in np.unique(N0):
            i = N0 == v
            out[i] = fn(data[i], v)
        return out

    # ---- conventional (OFDM-style, ICI-ignorant) ------------------------------------------
    def ls_freq(self, y):
        return (y @ self.F.conj()) / self.sp

    def conventional_mmse(self, y, N0):
        """Frequency-domain LMMSE R_HH (R_HH + N0 I)^-1 H_LS, written in its equivalent tap form
        (D^H D + N0 P^-1)^-1 D^H H_LS (push-through identity)."""
        DhD = self.D.conj().T @ self.D
        return self._per_n0(self.ls_freq(y), N0, lambda H, v: H @ np.linalg.solve(
            DhD + v * np.diag(1 / self.pdp), self.D.conj().T).T)

    # ---- model-aware (ICI-aware) ------------------------------------------------------------
    def model_ls(self, y, N0=None):
        return y @ np.linalg.pinv(self.Xp).T

    def model_lmmse(self, y, N0):
        XhX = self.Xp.conj().T @ self.Xp
        return self._per_n0(y, N0, lambda ys, v: ys @ np.linalg.solve(
            XhX + v * np.diag(1 / self.pdp), self.Xp.conj().T).T)


ESTIMATORS = {
    'Conventional MMSE (W/O DL)': 'conventional_mmse',
    'Model-aware LS': 'model_ls',
    'Model-aware LMMSE (linear bound)': 'model_lmmse',
}
