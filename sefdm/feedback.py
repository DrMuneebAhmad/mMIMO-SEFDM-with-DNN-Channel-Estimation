"""Resource-efficient VQ CSI feedback with a dynamically updated codebook (paper Sec. II-B, Alg. 1).

Each complex channel tap (one "channel element") is normalised by its mean power and quantised with
a 2-D vector codebook of 2^bits codewords (bits = 8, as in the paper's 8 bits per antenna element).
The codebook is pre-initialised by Lloyd/k-means on simulated channels (Alg. 1, line 7) and is
refreshed online: the selected codeword moves towards each new CSI vector (Alg. 1, line 21).
"""
import numpy as np
from .channel import nakagami_taps


class TapVQ:
    def __init__(self, cfg, rng, m_init=None, n_init=40_000, iters=40):
        self.cfg, self.scale = cfg, np.sqrt(cfg.pdp())
        self.eta = cfg.vq_eta
        h = nakagami_taps(rng, n_init, cfg.m_fading if m_init is None else m_init, cfg.pdp())
        x = (h / self.scale).reshape(-1)
        x = np.stack([x.real, x.imag], 1)
        K = 2 ** cfg.vq_bits
        cb = x[rng.choice(len(x), K, replace=False)].copy()
        for _ in range(iters):                                   # Lloyd iterations
            a = self._nearest(x, cb)
            sums = np.zeros_like(cb); np.add.at(sums, a, x)
            cnt = np.bincount(a, minlength=K)[:, None]
            cb = np.where(cnt > 0, sums / np.maximum(cnt, 1), cb)
        self.codebook = cb

    @staticmethod
    def _nearest(x, cb):
        d = (cb ** 2).sum(1)[None, :] - 2 * x @ cb.T          # |x|^2 is common to every codeword
        return d.argmin(1)

    def quantize(self, h, update=True):
        """h (B,L) complex taps -> quantised taps; optionally update the codebook (dynamic VQ)."""
        x = (h / self.scale).reshape(-1)
        x = np.stack([x.real, x.imag], 1)
        a = self._nearest(x, self.codebook)
        q = self.codebook[a]
        if update:
            for i in np.unique(a):                               # online k-means step per used codeword
                sel = a == i
                self.codebook[i] += self.eta * (x[sel].mean(0) - self.codebook[i])
        return (q[:, 0] + 1j * q[:, 1]).reshape(h.shape) * self.scale

    @property
    def bits_per_feedback(self):
        return self.cfg.vq_bits * len(self.cfg.delays)
