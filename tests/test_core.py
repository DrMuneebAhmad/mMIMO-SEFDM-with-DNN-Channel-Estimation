"""Core correctness checks. Run: python -m pytest -q tests"""
import numpy as np
from sefdm.config import Config
from sefdm.waveform import (sefdm_matrix, correlation_closed_form, constellation, slice_qam,
                            ser_awgn, ici_power)
from sefdm.channel import nakagami_taps, effective_matrix, freq_basis
from sefdm.receiver import lmmse_detect, lmmse_sinr
from sefdm.estimators import PilotModel
from sefdm.feedback import TapVQ

cfg = Config()


def test_ofdm_is_orthogonal():
    F = sefdm_matrix(1.0, cfg.N, cfg.Q)
    assert np.allclose(F.conj().T @ F, np.eye(cfg.N), atol=1e-12)
    assert np.allclose(ici_power(1.0, cfg.N, cfg.Q), 0, atol=1e-12)


def test_eq10_matches_gram():
    for a in cfg.alphas:
        F = sefdm_matrix(a, cfg.N, cfg.Q)
        assert np.allclose(correlation_closed_form(a, cfg.N, cfg.Q), (F.conj().T @ F).T, atol=1e-12)


def test_ici_grows_with_compression():
    ici = [ici_power(a, cfg.N, cfg.Q).mean() for a in cfg.alphas]
    assert all(np.diff(ici) > 0)


def test_constellations_unit_energy_and_slicing():
    for M in cfg.orders:
        p = constellation(M)
        assert len(p) == M and abs(np.mean(abs(p) ** 2) - 1) < 1e-12
        assert np.all(slice_qam(p, M) == np.arange(M))


def test_ser_formula_matches_monte_carlo():
    rng = np.random.default_rng(1)
    for M in cfg.orders:
        idx = rng.integers(0, M, 400_000)
        sinr = 10 ** (12 / 10)
        z = constellation(M)[idx] + (rng.standard_normal(idx.size) + 1j * rng.standard_normal(idx.size)) / np.sqrt(2 * sinr)
        mc = np.mean(slice_qam(z, M) != idx)
        assert abs(mc - ser_awgn(sinr, M)) < 4 * np.sqrt(mc / idx.size) + 1e-4


def test_nakagami_power():
    rng = np.random.default_rng(2)
    for m in (0.3, 0.5, 1.0, 2.0):
        h = nakagami_taps(rng, 200_000, m, cfg.pdp())
        assert np.allclose(np.mean(abs(h) ** 2, 0), cfg.pdp(), rtol=0.03)


def test_ofdm_channel_is_diagonal():
    rng = np.random.default_rng(3)
    h = nakagami_taps(rng, 5, 0.5, cfg.pdp())
    F = sefdm_matrix(1.0, cfg.N, cfg.Q)
    A = effective_matrix(h, F, cfg.delays)
    H = h @ freq_basis(1.0, cfg.N, cfg.Q, cfg.delays).T
    assert np.allclose(np.conj(np.swapaxes(A, 1, 2)) @ A, np.einsum('bk,kj->bkj', abs(H) ** 2, np.eye(cfg.N)), atol=1e-12)


def test_noiseless_detection_and_estimation_exact():
    rng = np.random.default_rng(4)
    h = nakagami_taps(rng, 50, 0.5, cfg.pdp())
    for a in cfg.alphas:
        pm = PilotModel(a, cfg)
        y = pm.receive(h, 0.0, rng)
        assert np.allclose(pm.model_ls(y), h, atol=1e-9)
        A = effective_matrix(h, pm.F, cfg.delays)
        idx = rng.integers(0, 16, (50, cfg.N, 1))
        s = constellation(16)[idx]
        est = lmmse_detect(A, A @ s, 1e-12)
        assert np.all(slice_qam(est, 16) == idx)


def test_sinr_prediction_matches_simulation():
    rng = np.random.default_rng(5)
    h = nakagami_taps(rng, 1, 0.5, cfg.pdp()).repeat(20000, 0)
    pm = PilotModel(0.8, cfg)
    A = effective_matrix(h[:1], pm.F, cfg.delays)
    N0 = 0.05
    idx = rng.integers(0, 4, (20000, cfg.N, 1))
    s = constellation(4)[idx]
    Ab = np.broadcast_to(A, (20000,) + A.shape[1:])
    y = Ab @ s + np.sqrt(N0 / 2) * (rng.standard_normal((20000, cfg.Q, 1)) + 1j * rng.standard_normal((20000, cfg.Q, 1)))
    z = lmmse_detect(Ab, y, N0)[..., 0]
    # Unbiased LMMSE output error variance = 1/SINR
    emp = np.mean(abs(z - s[..., 0]) ** 2, 0)
    assert np.allclose(emp, 1 / lmmse_sinr(A, N0)[0], rtol=0.06)


def test_vq_quantization_error_small_and_updates():
    rng = np.random.default_rng(6)
    vq = TapVQ(cfg, rng)
    h = nakagami_taps(rng, 20000, 0.5, cfg.pdp())
    hq = vq.quantize(h, update=False)
    assert np.mean(np.sum(abs(hq - h) ** 2, 1)) < 0.015      # about -19 dB
    before = vq.codebook.copy()
    vq.quantize(h[:100], update=True)
    assert not np.allclose(before, vq.codebook)


def test_conventional_mmse_tap_form_equals_frequency_form():
    rng = np.random.default_rng(7)
    h = nakagami_taps(rng, 30, 0.5, cfg.pdp())
    pm = PilotModel(0.8, cfg)
    N0 = 0.1
    y = pm.receive(h, N0, rng)
    Rhh = (pm.D * pm.pdp) @ pm.D.conj().T
    freq = pm.ls_freq(y) @ (Rhh @ np.linalg.inv(Rhh + N0 * np.eye(cfg.N))).T
    assert np.allclose(pm.true_H(pm.conventional_mmse(y, N0)), freq, atol=1e-9)
