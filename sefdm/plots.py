"""Figures (paper Fig. 2-4 analogues plus the closed-loop Algorithm 1 results)."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

INK, INK2, GRID = '#191919', '#666666', '#e3e3e3'
A_COL = {1.0: INK, 0.9: '#257de0', 0.8: '#f47230', 0.7: '#00b894'}
M_STY = {'QPSK': ('-', 'o'), '8-QAM': ('--', 's'), '16-QAM': (':', '^')}
E_COL = {'Conventional LS (ICI-ignorant)': ('#9c9c9c', ':', 'v'),
         'Conventional MMSE (W/O DL)': ('#f47230', '--', 's'),
         'Model-aware LS': ('#f2a600', '-.', 'x'),
         'Model-aware LMMSE (linear bound)': (INK, '--', '^'),
         'DNN (proposed)': ('#257de0', '-', 'o')}
S_COL = {'OFDM, fixed QPSK': ('#9c9c9c', ':', 'v'),
         'OFDM, adaptive M (DNN CSI)': (INK, '-', 'o'),
         'Joint alpha/M, conventional MMSE CSI (W/O DL)': ('#f47230', '--', 's'),
         'Joint alpha/M, DNN CSI + VQ (proposed)': ('#257de0', '-', 'D'),
         'Joint alpha/M, model-aware LMMSE CSI + VQ': ('#00b894', '-.', '^'),
         'Joint alpha/M, perfect CSI (reference)': ('#6a4ce2', '--', 'P')}
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#b5b5b5', 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.titlesize': 10.5,
                     'legend.frameon': False, 'legend.fontsize': 8.5})


def _ax(ax):
    ax.grid(True, color=GRID, lw=.8)
    ax.spines[['top', 'right']].set_visible(False)


def alabel(a):
    return 'OFDM (α = 1)' if a == 1 else f'SEFDM α = {a:g}'


def _save(fig, out, name):
    fig.savefig(Path(out) / f'{name}.png', dpi=160)
    fig.savefig(Path(out) / f'{name}.pdf')
    plt.close(fig)


def fig_ici(rows, spectra, corr, cfg, out):
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), layout='constrained')
    for a, (f, p) in spectra.items():
        ax[0].plot(f, 10 * np.log10(p + 1e-12), color=A_COL[a], lw=1.6, label=alabel(a))
    ax[0].set(xlim=(-6, cfg.N + 6), ylim=(-40, 2), xlabel='Frequency (OFDM tone spacings 1/T)',
              ylabel='Normalised PSD (dB)', title='(a) Power spectra: compression narrows the band')
    j = cfg.N // 2
    for a, g in corr.items():
        ax[1].plot(np.arange(cfg.N) - j, g[:, j], color=A_COL[a], marker='o', ms=4, lw=1.4, label=alabel(a))
    ax[1].set(xlabel='Subcarrier offset n − j', ylabel='|Γ(n, j)|  (eq. 10)',
              title=f'(b) Correlation with subcarrier j = {j}')
    al = [r['alpha'] for r in rows]
    vals = [r['mean_ici_power'] for r in rows]
    bars = ax[2].bar([f'{a:g}' for a in al], vals, color=[A_COL[a] for a in al], width=.55)
    for b, r in zip(bars, rows):
        txt = 'no ICI\n(orthogonal)' if r['alpha'] == 1 else \
            f"σ_i² = {r['mean_ici_power']:.3f}\n({r['mean_ici_db']:.1f} dB)\nλmin = {r['min_gram_eigenvalue']:.1e}"
        ax[2].text(b.get_x() + b.get_width() / 2, b.get_height() + max(vals) * .03, txt,
                   ha='center', va='bottom', fontsize=8.5, color=INK)
    ax[2].set(xlabel='Compression factor α', ylabel='Mean ICI power σ_i² (linear)', ylim=(0, max(vals) * 1.45),
              title='(c) ICI power and smallest Gram eigenvalue')
    for a in ax:
        _ax(a)
    ax[0].legend(); ax[1].legend()
    _save(fig, out, 'fig2_ici_and_spectrum')


def fig_ser(rows, cfg, out):
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True, layout='constrained')
    get = lambda a, mod: sorted((r['ebn0_db'], r['ser']) for r in rows if r['alpha'] == a and r['modulation'] == mod)
    for ax, a in zip(axs, [x for x in cfg.alphas if x < 1]):
        x, y = zip(*get(1.0, 'QPSK'))
        ax.semilogy(x, np.maximum(y, 1e-7), color=INK, lw=2, marker='*', ms=7, label='OFDM, α = 1 (QPSK)')
        for mod, (ls, mk) in M_STY.items():
            x, y = zip(*get(a, mod))
            ax.semilogy(x, np.maximum(y, 1e-7), color=A_COL[a], ls=ls, marker=mk, ms=5, mfc='white', lw=1.6,
                        label=f'SEFDM α = {a:g} ({mod})')
        ax.axhline(cfg.ser_target, color='#ec4647', lw=1, ls=(0, (4, 3)))
        ax.text(x[0], cfg.ser_target * 1.25, f'SER threshold θ = {cfg.ser_target:g}', color='#ec4647', fontsize=8)
        ax.set(xlabel='Eb/N0 (dB)', ylim=(1e-5, 1), title=f'({"abc"[axs.tolist().index(ax)]}) {round((1 - a) * 100)} % compression')
        _ax(ax); ax.legend(loc='lower left')
    axs[0].set_ylabel('Symbol error rate (SER)')
    fig.suptitle(f'SER of OFDM and SEFDM, Nakagami-m = {cfg.m_fading:g} multipath, perfect CSI, LMMSE detection', fontsize=11)
    _save(fig, out, 'fig3_ser_ofdm_vs_sefdm')


def fig_symbol_mse(rows, cfg, out):
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True, layout='constrained')
    for ax, mod in zip(axs, M_STY):
        for a in cfg.alphas:
            d = sorted((r['ebn0_db'], r['symbol_mse']) for r in rows if r['alpha'] == a and r['modulation'] == mod)
            x, y = zip(*d)
            ax.semilogy(x, np.maximum(y, 1e-6), color=A_COL[a], marker='o', ms=4, lw=1.6, label=alabel(a))
        ax.set(xlabel='Eb/N0 (dB)', title=f'{mod}', ylim=(1e-4, 2))
        _ax(ax); ax.legend(loc='lower left')
    axs[0].set_ylabel('MSE of detected symbols')
    fig.suptitle('Detected-symbol MSE without DL (conventional MMSE channel estimate + LMMSE detection)', fontsize=11)
    _save(fig, out, 'fig4a_symbol_mse_without_dl')


def fig_estimation(rows, cfg, out):
    fig, axs = plt.subplots(1, len(cfg.alphas), figsize=(15, 4.4), sharey=True, layout='constrained')
    for ax, a in zip(axs, cfg.alphas):
        for e, (c, ls, mk) in E_COL.items():
            d = sorted((r['snr_db'], r['nmse_db']) for r in rows if r['alpha'] == a and r['estimator'] == e and r['m'] == 'all')
            if d:
                x, y = zip(*d)
                ax.plot(x, y, color=c, ls=ls, marker=mk, ms=5, mfc='white', lw=1.7, label=e)
        ax.set(xlabel='Pilot SNR, Es/N0 (dB)', title=alabel(a))
        _ax(ax)
    axs[0].set_ylabel('Channel-estimation NMSE (dB)')
    axs[0].legend(loc='lower left')
    fig.suptitle('Channel estimation with and without DL (test channels with m ∈ {0.3, 0.4, 0.5})', fontsize=11)
    _save(fig, out, 'fig4b_channel_estimation_nmse')


def fig_capacity(rows, cfg, out):
    keys = [('se_eq14_ici_ignored', '(a) Paper eq. (14) style: ICI ignored'),
            ('se_optimal_receiver', '(b) ICI included, optimal (joint) receiver'),
            ('se_lmmse_receiver', '(c) ICI included, linear LMMSE receiver')]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True, layout='constrained')
    for ax, (k, t) in zip(axs, keys):
        for a in cfg.alphas:
            d = sorted((r['snr_db'], r[k]) for r in rows if r['alpha'] == a)
            x, y = zip(*d)
            ax.plot(x, y, color=A_COL[a], marker='o', ms=3.5, lw=1.7, label=alabel(a))
        ax.set(xlabel='SNR, Es/N0 (dB)', title=t)
        _ax(ax); ax.legend(loc='upper left')
    axs[0].set_ylabel('Spectral efficiency (bit/s/Hz)')
    fig.suptitle(f'Ergodic spectral efficiency, Nakagami-m = {cfg.m_fading:g}, perfect CSI (no CP/pilot overhead)', fontsize=11)
    _save(fig, out, 'fig4c_spectral_efficiency')


def fig_adaptive(rows, mode_rows, cfg, out):
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.8), layout='constrained')
    for name, (c, ls, mk) in S_COL.items():
        d = sorted((r['snr_db'], r['mean_se'], r['goodput_se'], r['ser']) for r in rows if r['scheme'] == name)
        if not d:
            continue
        x, se, gp, ser = map(np.array, zip(*d))
        kw = dict(color=c, ls=ls, marker=mk, ms=5, mfc='white', lw=1.7, label=name)
        axs[0].plot(x, se, **kw); axs[1].plot(x, gp, **kw)
        axs[2].semilogy(x, np.maximum(ser, 1e-6), **kw)
    axs[0].set(xlabel='Average SNR, Es/N0 (dB)', ylabel='bit/s/Hz', title='(a) Mean spectral efficiency (incl. CP and pilot overhead)')
    axs[1].set(xlabel='Average SNR, Es/N0 (dB)', ylabel='bit/s/Hz', title='(b) Goodput: correctly detected symbols only')
    axs[2].axhline(cfg.ser_target, color='#ec4647', lw=1, ls=(0, (4, 3)))
    axs[2].text(0.5, cfg.ser_target * 1.2, f'target θ = {cfg.ser_target:g}', color='#ec4647', fontsize=8)
    axs[2].set(xlabel='Average SNR, Es/N0 (dB)', ylabel='SER of transmitted symbols', title='(c) Measured SER (all frames, incl. fallback frames)', ylim=(1e-5, 1))
    for a in axs:
        _ax(a)
    axs[0].legend(loc='upper left', fontsize=7.8)
    fig.suptitle('Algorithm 1 closed loop: adaptive α and M with quantised CSI feedback (Nakagami-m = %g)' % cfg.m_fading, fontsize=11)
    _save(fig, out, 'fig5_adaptive_selection')

    name = 'Joint alpha/M, DNN CSI + VQ (proposed)'
    snrs = sorted({r['snr_db'] for r in mode_rows})
    cats = [(a, m) for a in cfg.alphas for m in M_STY] + [(None, 'outage')]
    fig, ax = plt.subplots(figsize=(10, 4.6), layout='constrained')
    bottom = np.zeros(len(snrs))
    shade = {'QPSK': 1.0, '8-QAM': .62, '16-QAM': .35}
    for a, m in cats:
        v = np.array([sum(r['fraction'] for r in mode_rows if r['scheme'] == name and r['snr_db'] == s and
                          r['modulation'] == m and (a is None or r['alpha'] == a)) for s in snrs])
        if v.sum() == 0:
            continue
        col = '#d9d9d9' if a is None else A_COL[a]
        ax.bar([str(s) for s in snrs], v, bottom=bottom, color=col, alpha=1 if a is None else shade[m],
               edgecolor='white', lw=1.2, label='outage' if a is None else f'α = {a:g}, {m}')
        bottom += v
    ax.set(xlabel='Average SNR, Es/N0 (dB)', ylabel='Fraction of frames', title='Modes chosen by the proposed controller')
    ax.legend(ncol=1, bbox_to_anchor=(1.01, 1), loc='upper left')
    ax.spines[['top', 'right']].set_visible(False)
    _save(fig, out, 'fig6_mode_usage')


def fig_mimo_vq(mimo_rows, vq_rows, cfg, out):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4), layout='constrained')
    cols = {'perfect CSI': INK, 'uplink pilots, 10 dB': '#257de0', 'uplink pilots, 0 dB': '#f47230'}
    for csi, c in cols.items():
        d = sorted((r['antennas'], r['mean_sinr_db'], r['p05_sinr_db']) for r in mimo_rows if r['csi'] == csi)
        M, mean, p5 = zip(*d)
        axs[0].plot(M, mean, color=c, marker='o', lw=1.8, label=f'{csi}: mean')
        axs[0].plot(M, p5, color=c, marker='o', mfc='white', ls='--', lw=1.2, label=f'{csi}: 5th percentile')
    axs[0].set_xscale('log', base=2)
    axs[0].set(xlabel='BS antennas M', ylabel='Per-user SINR after ZF (dB)',
               title=f'(a) ZF beamforming, K = {cfg.mimo_K} users, total SNR 10 dB')
    vcol = {'static': '#f47230', 'dynamic': '#257de0'}
    for case, ls in zip(sorted({r['case'] for r in vq_rows}), ['-', '--']):
        for cb, c in vcol.items():
            d = [(r['step'], r['quantization_mse_db']) for r in vq_rows if r['case'] == case and r['codebook'] == cb]
            x, y = zip(*d)
            y = np.convolve(y, np.ones(10) / 10, mode='valid')
            axs[1].plot(x[9:], y, color=c, ls=ls, lw=1.6, label=f'{cb} codebook — {case}')
    axs[1].set(xlabel='Feedback round', ylabel='Quantisation MSE (dB, 10-round mean)',
               title=f'(b) {cfg.vq_bits}-bit per-tap VQ feedback: static vs dynamic codebook')
    for a in axs:
        _ax(a)
    axs[0].legend(fontsize=7.8)
    axs[1].legend(fontsize=7.8, loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2)
    _save(fig, out, 'fig7_mmimo_zf_and_vq')


def fig_training(infos, out):
    fig, ax = plt.subplots(figsize=(7.5, 4.2), layout='constrained')
    for info in infos:
        a = info['alpha']
        ax.plot([h['epoch'] for h in info['history']], [h['val_loss'] for h in info['history']],
                color=A_COL[a], lw=1.7, marker='o', ms=3, label=f"{alabel(a)}: {info['epochs_run']} epochs")
    ax.set_yscale('log')
    ax.set(xlabel='Epoch', ylabel='Validation loss (weighted MSE)', title='DNN training, one network per α (early stopping)')
    _ax(ax); ax.legend()
    _save(fig, out, 'fig_dnn_training')
