"""Algorithm 1: adaptive compression (alpha) and modulation (M) selection from quantised CSI feedback.

For every candidate mode the transmitter predicts the per-subcarrier post-LMMSE SINR from the fed-back
channel taps. Following paper eq. (15), where the error probability depends on 2*sigma_e^2 + 2*N0,
the channel-estimation error is added to the per-stream noise: N0_eff = N0 + sigma_e^2. Here sigma_e^2 is
the per-subcarrier error variance E|H_k - H_k_hat|^2 of the receiver's estimate: for a tap error e the
error term C_e f_k s_k has energy |E(f_k)|^2 (exact for alpha = 1), so the error at the subcarrier
frequencies, not the total tap error, is what the detector suffers. VQ quantisation only perturbs the
transmitter's prediction, not the detection.

If no mode meets theta, the controller either falls back to the most robust mode, OFDM (alpha = 1) with
QPSK (default: the paper's loop always transmits, and poor channels call for alpha -> 1 to avoid ICI),
or declares an outage (fallback=False). The predicted SER of the mode is the subcarrier
average of the exact Gaussian-noise QAM SER. Among the modes whose predicted SER meets the threshold
theta, the one with the highest spectral efficiency is chosen; if none qualifies, the frame is an
outage (nothing is sent).
"""
import numpy as np
from .waveform import sefdm_matrix, ser_awgn, nominal_se
from .channel import effective_matrix
from .receiver import lmmse_sinr


class ModeSelector:
    def __init__(self, cfg, modes):
        self.cfg, self.modes = cfg, list(modes)
        self.F = {a: sefdm_matrix(a, cfg.N, cfg.Q) for a in {m[0] for m in self.modes}}
        self.se = np.array([nominal_se(a, M, cfg) for a, M in self.modes])
        robust = [i for i, m in enumerate(self.modes) if m == (1.0, min(cfg.orders))]
        self.robust = robust[0] if robust else int(np.argmin(self.se))

    def predict_ser(self, h_fb, N0, sigma_e2):
        """h_fb (B,L) fed-back taps, sigma_e2 (B,) CSI error variance -> predicted SER (B, n_modes)."""
        N0_eff = N0 + np.asarray(sigma_e2)
        out = np.empty((h_fb.shape[0], len(self.modes)))
        cache = {}
        for j, (a, M) in enumerate(self.modes):
            if a not in cache:
                A = effective_matrix(h_fb, self.F[a], self.cfg.delays)
                cache[a] = lmmse_sinr(A, np.broadcast_to(N0_eff, (h_fb.shape[0],)))
            out[:, j] = ser_awgn(cache[a], M).mean(1)
        return out

    def choose(self, pred_ser, theta, fallback=True):
        """Index of the chosen mode per frame and a flag telling whether theta was met.
        Without a feasible mode: most robust mode (fallback=True) or -1 = outage."""
        ok = pred_ser <= theta
        score = np.where(ok, self.se[None, :], -np.inf)
        best = score.argmax(1)
        met = ok.any(1)
        other = np.full(len(best), self.robust if fallback else -1)
        return np.where(met, best, other), met


def all_modes(cfg, alphas=None, orders=None):
    alphas = cfg.alphas if alphas is None else alphas
    orders = cfg.orders if orders is None else orders
    return [(a, M) for a in alphas for M in orders]
