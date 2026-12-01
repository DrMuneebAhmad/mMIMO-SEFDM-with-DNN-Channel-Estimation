"""Frequency-selective block Nakagami-m channel with cyclic prefix."""
import numpy as np


def nakagami_taps(rng, n, m, pdp):
    """n x L complex taps. |h_l|^2 ~ Gamma(shape=m, scale=p_l/m), uniform phase, E|h_l|^2 = p_l.
    m may be a scalar or an array of length n (one m per realization)."""
    pdp = np.asarray(pdp)
    m = np.broadcast_to(np.asarray(m, float), (n,))[:, None]
    power = rng.gamma(m, 1.0, (n, pdp.size)) / m * pdp
    return np.sqrt(power) * np.exp(2j * np.pi * rng.random((n, pdp.size)))


def tap_vector(h, delays, Q):
    """Place L taps at their delays in a length-Q impulse response."""
    g = np.zeros(h.shape[:-1] + (Q,), complex)
    g[..., list(delays)] = h
    return g


def effective_matrix(h, F, delays):
    """A = C_h F (CP removal turns the linear channel into a circular one). Shapes: h (B,L), F (Q,N) -> (B,Q,N)."""
    Q = F.shape[0]
    Hf = np.fft.fft(tap_vector(h, delays, Q), axis=-1)       # (B,Q)
    return np.fft.ifft(Hf[:, :, None] * np.fft.fft(F, axis=0)[None], axis=1)


def circ_apply(h, x, delays):
    """Circular convolution of each row of x (B,Q) with taps h (B,L)."""
    Q = x.shape[-1]
    return np.fft.ifft(np.fft.fft(tap_vector(h, delays, Q), axis=-1) * np.fft.fft(x, axis=-1), axis=-1)


def freq_basis(alpha, N, Q, delays):
    """D[k, l] = exp(-j 2 pi alpha k d_l / Q): channel frequency response at the SEFDM subcarriers."""
    return np.exp(-2j * np.pi * alpha * np.arange(N)[:, None] * np.asarray(delays)[None, :] / Q)
