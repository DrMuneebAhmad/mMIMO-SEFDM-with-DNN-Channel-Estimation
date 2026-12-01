"""SEFDM waveform, subcarrier correlation (paper eq. 10), ICI, PSD and QAM alphabets."""
import numpy as np


def sefdm_matrix(alpha, N, Q):
    """F_alpha[q, k] = exp(j 2 pi alpha q k / Q) / sqrt(Q)   (paper eq. 1/9, Q x N)."""
    q = np.arange(Q)[:, None]
    k = np.arange(N)[None, :]
    return np.exp(2j * np.pi * alpha * q * k / Q) / np.sqrt(Q)


def correlation_closed_form(alpha, N, Q):
    """Paper eq. (10): Gamma[n, j] = (1/Q)(1 - e^{j2pi alpha (n-j)}) / (1 - e^{j2pi alpha (n-j)/Q})."""
    d = np.arange(N)[:, None] - np.arange(N)[None, :]
    with np.errstate(invalid='ignore', divide='ignore'):
        g = (1 - np.exp(2j * np.pi * alpha * d)) / (1 - np.exp(2j * np.pi * alpha * d / Q)) / Q
    g[d == 0] = 1.0
    return g


def ici_power(alpha, N, Q):
    """sigma_i^2 for every subcarrier j: sum_{n != j} |Gamma[n, j]|^2 (paper Section III-A)."""
    g = np.abs(correlation_closed_form(alpha, N, Q)) ** 2
    return g.sum(0) - 1.0


def psd(alpha, N, Q, n_blocks=400, oversample=8, rng=None):
    """Average power spectral density of random QPSK SEFDM blocks (frequency in OFDM tone widths)."""
    rng = np.random.default_rng(0) if rng is None else rng
    s = (rng.choice([-1, 1], (n_blocks, N)) + 1j * rng.choice([-1, 1], (n_blocks, N))) / np.sqrt(2)
    x = s @ sefdm_matrix(alpha, N, Q).T                    # (blocks, Q)
    nfft = Q * oversample
    X = np.fft.fft(x, nfft, axis=1)
    p = np.mean(np.abs(X) ** 2, 0)
    f = np.fft.fftfreq(nfft, d=1.0) * Q                    # in units of 1/T (OFDM tone spacing)
    order = np.argsort(f)
    return f[order], p[order] / p.max()


# ----------------------------- QAM ---------------------------------------------------------
def constellation(M):
    """Unit-average-energy alphabets: QPSK, rectangular 8-QAM (4x2), square 16-QAM."""
    if M == 4:
        lv_i, lv_q = np.array([-1, 1]), np.array([-1, 1])
    elif M == 8:
        lv_i, lv_q = np.array([-3, -1, 1, 3]), np.array([-1, 1])
    elif M == 16:
        lv_i, lv_q = np.array([-3, -1, 1, 3]), np.array([-3, -1, 1, 3])
    else:
        raise ValueError('supported orders: 4, 8, 16')
    pts = (lv_i[:, None] + 1j * lv_q[None, :]).reshape(-1)
    return pts / np.sqrt(np.mean(np.abs(pts) ** 2))


def rect_levels(M):
    return {4: (2, 2), 8: (4, 2), 16: (4, 4)}[M]


def slice_qam(z, M):
    """Nearest-point decisions; returns symbol indices into constellation(M)."""
    pts = constellation(M)
    return np.argmin(np.abs(z[..., None] - pts) ** 2, axis=-1)


def ser_awgn(sinr, M):
    """Exact SER of rectangular QAM in complex Gaussian noise at per-symbol SINR (Es = 1)."""
    from scipy.special import erfc
    mi, mq = rect_levels(M)
    pts = constellation(M)
    half = np.min(np.abs(np.diff(np.unique(np.round(pts.real, 12))))) / 2   # half the minimum distance
    qf = 0.5 * erfc(half * np.sqrt(np.maximum(sinr, 0)))                     # Q(d / sigma), sigma^2 = 1/(2 sinr)
    pi_ = 2 * (1 - 1 / mi) * qf
    pq_ = 2 * (1 - 1 / mq) * qf
    return 1 - (1 - pi_) * (1 - pq_)


def nominal_se(alpha, M, cfg, overheads=True):
    """Data bits per second per Hz. Bandwidth B*T = alpha(N-1)+1 tone widths.
    With overheads: CP time and one pilot block per frame of S data blocks are charged."""
    se = cfg.N * np.log2(M) / (alpha * (cfg.N - 1) + 1)
    if overheads:
        se *= cfg.Q / (cfg.Q + cfg.cp) * cfg.data_blocks / (cfg.data_blocks + 1)
    return se
