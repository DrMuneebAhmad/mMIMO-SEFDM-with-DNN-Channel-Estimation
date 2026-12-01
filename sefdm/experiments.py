"""All numerical experiments. Each returns plain lists/dicts that are written to CSV/JSON."""
import numpy as np
from .waveform import (sefdm_matrix, correlation_closed_form, ici_power, psd, constellation,
                       slice_qam, nominal_se)
from .channel import nakagami_taps, effective_matrix
from .receiver import gram, lmmse_detect
from .estimators import PilotModel, ESTIMATORS
from .feedback import TapVQ
from .adaptive import ModeSelector, all_modes
from .mmimo import zf_sinr

MOD_NAME = {4: 'QPSK', 8: '8-QAM', 16: '16-QAM'}


def cn(rng, shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


# ------------------------------------------------------------------ Fig. 2: ICI and spectrum
def exp_ici(cfg):
    rows, spectra, corr = [], {}, {}
    for a in cfg.alphas:
        F = sefdm_matrix(a, cfg.N, cfg.Q)
        lam = np.linalg.eigvalsh(F.conj().T @ F)
        ici = ici_power(a, cfg.N, cfg.Q)
        rows.append({'alpha': a, 'mean_ici_power': ici.mean(), 'max_ici_power': ici.max(),
                     'mean_ici_db': 10 * np.log10(max(ici.mean(), 1e-300)),
                     'min_gram_eigenvalue': lam.min(), 'gram_condition_number': lam.max() / lam.min(),
                     'nominal_bandwidth_tones': a * (cfg.N - 1) + 1})
        spectra[a] = psd(a, cfg.N, cfg.Q)
        corr[a] = np.abs(correlation_closed_form(a, cfg.N, cfg.Q))
    return rows, spectra, corr


# ------------------------------------------------------------------ Fig. 3: SER, perfect CSI
def exp_ser(cfg, rng, chunk=4000):
    B = cfg.ser_blocks
    h = nakagami_taps(rng, B, cfg.m_fading, cfg.pdp())
    u = rng.random((B, cfg.N))
    noise = cn(rng, (B, cfg.Q))
    errs = {}
    for a in cfg.alphas:
        F = sefdm_matrix(a, cfg.N, cfg.Q)
        for c0 in range(0, B, chunk):
            sl = slice(c0, c0 + chunk)
            A = effective_matrix(h[sl], F, cfg.delays)
            lam, U = np.linalg.eigh(gram(A))
            Uh = np.conj(np.swapaxes(U, 1, 2))
            un = (Uh @ (np.conj(np.swapaxes(A, 1, 2)) @ noise[sl, :, None]))[..., 0]
            U2 = np.abs(U) ** 2
            for M in cfg.orders:
                idx = np.minimum((u[sl] * M).astype(int), M - 1)
                s = constellation(M)[idx]
                us = (Uh @ s[..., None])[..., 0]
                for eb in cfg.ser_ebn0_db:
                    N0 = 1.0 / (np.log2(M) * 10 ** (eb / 10))
                    t = (lam * us + np.sqrt(N0) * un) / (lam + N0)
                    z = (U @ t[..., None])[..., 0] / ((U2 @ (lam / (lam + N0))[..., None])[..., 0])
                    key = (a, M, eb)
                    errs[key] = errs.get(key, 0) + int(np.sum(slice_qam(z, M) != idx))
    rows = []
    for (a, M, eb), e in errs.items():
        n = B * cfg.N
        rows.append({'alpha': a, 'modulation': MOD_NAME[M], 'order': M, 'ebn0_db': eb, 'ser': e / n,
                     'symbol_errors': e, 'symbols': n})
    return rows


# ------------------------------------------------------------------ Fig. 4(b): channel estimation
def exp_estimation(cfg, dnns, rng):
    rows = []
    for a in cfg.alphas:
        pm = PilotModel(a, cfg)
        ests = {k: getattr(pm, f) for k, f in ESTIMATORS.items()}
        ests['DNN (proposed)'] = dnns[a]
        for snr in cfg.est_snr_db:
            n, N0 = cfg.est_test_per_snr, 10 ** (-snr / 10)
            m = rng.choice(cfg.m_train, n)
            h = nakagami_taps(rng, n, m, cfg.pdp())
            y = pm.receive(h, N0, rng)
            H = pm.true_H(h)
            for name, f in [('Conventional LS (ICI-ignorant)', None)] + list(ests.items()):
                if f is None:                       # per-subcarrier LS: frequency domain only
                    Hh, eT = pm.ls_freq(y), np.full(n, np.nan)
                else:
                    th = f(y, N0)
                    Hh, eT = pm.true_H(th), np.sum(np.abs(th - h) ** 2, 1)
                eH = np.mean(np.abs(Hh - H) ** 2, 1)
                for ms in ['all'] + list(cfg.m_train):
                    sel = np.ones(n, bool) if ms == 'all' else m == ms
                    nmse = eH[sel].mean() / np.mean(np.abs(H[sel]) ** 2)
                    rows.append({'alpha': a, 'snr_db': snr, 'estimator': name, 'm': ms,
                                 'nmse': nmse, 'nmse_db': 10 * np.log10(nmse),
                                 'nmse_se_db': 4.343 * eH[sel].std() / np.sqrt(sel.sum()) / eH[sel].mean(),
                                 'freq_error_variance': eH[sel].mean(),
                                 'tap_error_variance': eT[sel].mean(),
                                 'tap_nmse_db': 10 * np.log10(eT[sel].mean() / np.mean(np.sum(np.abs(h[sel]) ** 2, 1))),
                                 'n': int(sel.sum())})
    return rows


def error_table(est_rows, m):
    """Per-subcarrier error variance sigma_e^2[(estimator, alpha)] vs SNR (dB), for the fading law m."""
    tab = {}
    for r in est_rows:
        if r['m'] == m:
            if np.isfinite(r['tap_error_variance']):
                tab.setdefault((r['estimator'], r['alpha']), []).append((r['snr_db'], r['freq_error_variance']))
    return {k: np.array(sorted(v)) for k, v in tab.items()}


def lookup(tab, est, alpha, snr):
    v = tab[(est, alpha)]
    return 10 ** np.interp(snr, v[:, 0], np.log10(v[:, 1]))


# ------------------------------------------------------------------ Fig. 4(a): symbol MSE w/o DL
def exp_symbol_mse(cfg, rng, S=4):
    B = cfg.mse_blocks
    h = nakagami_taps(rng, B, cfg.m_fading, cfg.pdp())
    pn = cn(rng, (B, cfg.Q))
    u = rng.random((B, cfg.N, S))
    dn = cn(rng, (B, cfg.Q, S))
    rows = []
    for a in cfg.alphas:
        pm = PilotModel(a, cfg)
        A = effective_matrix(h, pm.F, cfg.delays)
        for eb in cfg.ser_ebn0_db:
            for M in cfg.orders:
                N0 = 1.0 / (np.log2(M) * 10 ** (eb / 10))
                h_hat = pm.conventional_mmse(pm.receive(h, N0, noise=pn), N0)
                Ah = effective_matrix(h_hat, pm.F, cfg.delays)
                idx = np.minimum((u * M).astype(int), M - 1)
                s = constellation(M)[idx]
                z = lmmse_detect(Ah, A @ s + np.sqrt(N0) * dn, N0)
                dec = slice_qam(z, M)
                rows.append({'alpha': a, 'modulation': MOD_NAME[M], 'order': M, 'ebn0_db': eb,
                             'symbol_mse': np.mean(np.abs(constellation(M)[dec] - s) ** 2),
                             'soft_mse': np.mean(np.abs(z - s) ** 2), 'ser': np.mean(dec != idx)})
    return rows


# ------------------------------------------------------------------ Fig. 4(c): spectral efficiency
def exp_capacity(cfg, rng):
    B = cfg.cap_frames
    h = nakagami_taps(rng, B, cfg.m_fading, cfg.pdp())
    rows = []
    for a in cfg.alphas:
        pm = PilotModel(a, cfg)
        A = effective_matrix(h, pm.F, cfg.delays)
        lam, U = np.linalg.eigh(gram(A))
        lam = np.maximum(lam, 0)
        U2 = np.abs(U) ** 2
        H2 = np.abs(pm.true_H(h)) ** 2
        bw = a * (cfg.N - 1) + 1
        for snr in cfg.cap_snr_db:
            N0 = 10 ** (-snr / 10)
            ici_free = np.log2(1 + H2 / N0).sum(1) / bw
            joint = np.log2(1 + lam / N0).sum(1) / bw
            mmse = (U2 @ (N0 / (lam + N0))[..., None])[..., 0]
            lin = np.log2(1 / mmse).sum(1) / bw
            rows.append({'alpha': a, 'snr_db': snr, 'se_eq14_ici_ignored': ici_free.mean(),
                         'se_optimal_receiver': joint.mean(), 'se_lmmse_receiver': lin.mean()})
    return rows


# ------------------------------------------------------------------ mMIMO ZF
def exp_mmimo(cfg, rng, snr_db=10.0):
    rows = []
    for M in cfg.mimo_M:
        for label, ul in (('perfect CSI', None), ('uplink pilots, 0 dB', 0.0), ('uplink pilots, 10 dB', 10.0)):
            sinr, gain = zf_sinr(M, cfg.mimo_K, snr_db, ul, cfg.mimo_trials, rng, cfg.m_fading)
            d = 10 * np.log10(sinr)
            rows.append({'antennas': M, 'users': cfg.mimo_K, 'csi': label, 'dl_snr_db': snr_db,
                         'mean_sinr_db': 10 * np.log10(sinr.mean()), 'p05_sinr_db': np.percentile(d, 5),
                         'gain_cov': gain.std() / gain.mean(),
                         'array_gain_theory_db': 10 * np.log10(max(M - cfg.mimo_K + 1, 1) * 10 ** (snr_db / 10) / cfg.mimo_K)})
    return rows


# ------------------------------------------------------------------ dynamic codebook
def exp_vq(cfg, rng, steps=300, batch=40):
    rows = []
    for label, m_init, m_env in (('matched (codebook m=0.5, channel m=0.5)', 0.5, 0.5),
                                 ('mismatched (codebook m=2, channel m=0.3)', 2.0, 0.3)):
        for dynamic in (False, True):
            r = np.random.default_rng(cfg.seed + 77)
            vq = TapVQ(cfg, r, m_init=m_init)
            for t in range(steps):
                h = nakagami_taps(r, batch, m_env, cfg.pdp())
                e = np.mean(np.sum(np.abs(vq.quantize(h, update=dynamic) - h) ** 2, 1))
                rows.append({'case': label, 'codebook': 'dynamic' if dynamic else 'static', 'step': t,
                             'quantization_mse_db': 10 * np.log10(e)})
    return rows


# ------------------------------------------------------------------ Algorithm 1 closed loop
def schemes(cfg):
    modes = all_modes(cfg)
    ofdm = all_modes(cfg, alphas=(1.0,))
    return {
        'OFDM, fixed QPSK': dict(est='DNN (proposed)', modes=[(1.0, 4)], quantize=True, fixed=True),
        'OFDM, adaptive M (DNN CSI)': dict(est='DNN (proposed)', modes=ofdm, quantize=True, fixed=False),
        'Joint alpha/M, conventional MMSE CSI (W/O DL)': dict(est='Conventional MMSE (W/O DL)', modes=modes, quantize=True, fixed=False),
        'Joint alpha/M, DNN CSI + VQ (proposed)': dict(est='DNN (proposed)', modes=modes, quantize=True, fixed=False),
        'Joint alpha/M, model-aware LMMSE CSI + VQ': dict(est='Model-aware LMMSE (linear bound)', modes=modes, quantize=True, fixed=False),
        'Joint alpha/M, perfect CSI (reference)': dict(est='perfect', modes=modes, quantize=False, fixed=False),
    }


def exp_adaptive(cfg, dnns, err_tab, rng, log=print):
    pms = {a: PilotModel(a, cfg) for a in cfg.alphas}
    est_fn = {}
    for a, pm in pms.items():
        est_fn[('DNN (proposed)', a)] = dnns[a]
        for k, f in ESTIMATORS.items():
            est_fn[(k, a)] = getattr(pm, f)
    vq_rng = np.random.default_rng(cfg.seed + 5)
    vq0 = TapVQ(cfg, vq_rng)
    hq = nakagami_taps(vq_rng, 20000, cfg.m_fading, cfg.pdp())
    q_err = float(np.mean(np.sum(np.abs(vq0.quantize(hq, update=False) - hq) ** 2, 1)))
    L, S, N = len(cfg.delays), cfg.data_blocks, cfg.N
    T, W = cfg.adapt_steps, cfg.adapt_lanes
    rows, mode_rows = [], []
    for snr in cfg.adapt_snr_db:
        N0 = 10 ** (-snr / 10)
        H = nakagami_taps(rng, T * W, cfg.m_fading, cfg.pdp()).reshape(T, W, L)
        PN = cn(rng, (T, W, cfg.Q))
        U = rng.random((T, W, N, S))
        DN = cn(rng, (T, W, cfg.Q, S))
        for name, sc in schemes(cfg).items():
            sel = ModeSelector(cfg, sc['modes'])
            vq = TapVQ.__new__(TapVQ); vq.__dict__.update(vq0.__dict__); vq.codebook = vq0.codebook.copy()
            alpha_prev = np.ones(W)
            se_all, good_all, frame_err, sent, errs = [], [], [], 0, 0
            counts = np.zeros(len(sc['modes']) + 1, int)
            n_below, err_met, sent_met = 0, 0, 0
            for t in range(T):
                h = H[t]
                if sc['est'] == 'perfect':
                    h_rx, sig = h, np.zeros(W)
                else:
                    h_rx, sig = np.empty_like(h), np.empty(W)
                    for a in np.unique(alpha_prev):
                        i = alpha_prev == a
                        y = pms[a].receive(h[i], N0, noise=PN[t, i])
                        h_rx[i] = est_fn[(sc['est'], a)](y, N0)
                        sig[i] = lookup(err_tab, sc['est'], a, snr)
                # Quantisation only perturbs the transmitter's prediction; the receiver detects with its own
                # unquantised estimate, so only the estimation error enters N0_eff (paper eq. 15).
                h_fb = vq.quantize(h_rx) if sc['quantize'] else h_rx
                if sc['fixed']:
                    choice, met = np.zeros(W, int), np.ones(W, bool)
                else:
                    choice, met = sel.choose(sel.predict_ser(h_fb, N0, sig), cfg.ser_target, cfg.fallback)
                n_below += int((~met).sum())
                counts += np.bincount(choice + 1, minlength=len(sc['modes']) + 1)
                se_f, good_f = np.zeros(W), np.zeros(W)
                for j in np.unique(choice[choice >= 0]):
                    i = choice == j
                    a, M = sc['modes'][j]
                    F = pms[a].F
                    idx = np.minimum((U[t, i] * M).astype(int), M - 1)
                    s = constellation(M)[idx]
                    y = effective_matrix(h[i], F, cfg.delays) @ s + np.sqrt(N0) * DN[t, i]
                    z = lmmse_detect(effective_matrix(h_rx[i], F, cfg.delays), y, N0)
                    e = (slice_qam(z, M) != idx).reshape(i.sum(), -1)
                    se_f[i] = nominal_se(a, M, cfg)
                    good_f[i] = se_f[i] * (1 - e.mean(1))
                    errs += int(e.sum()); sent += e.size
                    mi = met[i]
                    err_met += int(e[mi].sum()); sent_met += e[mi].size
                    frame_err.extend(e.mean(1))
                se_all.append(se_f); good_all.append(good_f)
                alpha_prev = np.where(choice >= 0, np.array([m[0] for m in sc['modes']] + [1.0])[choice], alpha_prev)
            se_all, good_all, fe = np.concatenate(se_all), np.concatenate(good_all), np.asarray(frame_err)
            ser = errs / sent if sent else np.nan
            rows.append({'snr_db': snr, 'scheme': name, 'mean_se': se_all.mean(),
                         'se_ci95': 1.96 * se_all.std() / np.sqrt(se_all.size),
                         'goodput_se': good_all.mean(), 'ser': ser,
                         'ser_frames_meeting_theta': err_met / sent_met if sent_met else np.nan,
                         'ser_ci95': 1.96 * fe.std() / np.sqrt(max(fe.size, 1)) if fe.size else np.nan,
                         'outage': counts[0] / counts.sum(), 'below_threshold': n_below / counts.sum(),
                         'frames': int(counts.sum()),
                         'symbols_sent': sent, 'symbol_errors': errs,
                         'quantization_error_variance': q_err if sc['quantize'] else 0.0})
            for j, (a, M) in enumerate(sc['modes']):
                mode_rows.append({'snr_db': snr, 'scheme': name, 'alpha': a, 'modulation': MOD_NAME[M],
                                  'fraction': counts[j + 1] / counts.sum()})
            mode_rows.append({'snr_db': snr, 'scheme': name, 'alpha': np.nan, 'modulation': 'outage',
                              'fraction': counts[0] / counts.sum()})
            log(f'  SNR {snr:2d} dB | {name:46s} SE {se_all.mean():.3f} goodput {good_all.mean():.3f} '
                f'SER {ser:.2e} outage {counts[0] / counts.sum():.3f} below-theta {n_below / counts.sum():.3f}')
    return rows, mode_rows
