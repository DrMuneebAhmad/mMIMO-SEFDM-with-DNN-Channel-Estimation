"""Run every experiment of the improved adaptive mMIMO-SEFDM simulation.

    python run_all.py              # full run (about 25-40 min on 2 CPU cores, most of it DNN training)
    python run_all.py --quick      # smoke run with small sizes (a few minutes)
    python run_all.py --reuse-dnn  # skip training, load models/dnn_alpha_*.pt
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np
import torch

from sefdm.config import Config, quick_config
from sefdm import experiments as ex
from sefdm import plots
from sefdm.dnn import train_alpha, DNNEstimator, ChannelDNN
from sefdm.estimators import PilotModel

ROOT = Path(__file__).resolve().parent


def write_csv(rows, path):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.10g}' if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--reuse-dnn', action='store_true')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    cfg = quick_config() if args.quick else Config()
    out = Path(args.out) if args.out else ROOT / ('results_quick' if args.quick else 'results')
    fig_dir, mdl_dir = out / 'figures', ROOT / ('models_quick' if args.quick else 'models')
    for d in (out, fig_dir, mdl_dir):
        d.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    logf = open(out / 'run_log.txt', 'w')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n'); logf.flush()

    (out / 'config.json').write_text(cfg.to_json())
    seeds = np.random.SeedSequence(cfg.seed).spawn(10)
    rng = lambda i: np.random.default_rng(seeds[i])
    t0 = time.time()
    summary = {}

    log('[1/8] ICI, correlation (eq. 10) and spectrum')
    ici_rows, spectra, corr = ex.exp_ici(cfg)
    write_csv(ici_rows, out / 'ici_analysis.csv')
    plots.fig_ici(ici_rows, spectra, corr, cfg, fig_dir)

    log('[2/8] SER of OFDM vs SEFDM (perfect CSI)')
    ser_rows = ex.exp_ser(cfg, rng(1))
    write_csv(ser_rows, out / 'ser_perfect_csi.csv')
    plots.fig_ser(ser_rows, cfg, fig_dir)

    log('[3/8] DNN channel estimators, one per alpha')
    dnns, infos = {}, []
    for k, a in enumerate(cfg.alphas):
        path = mdl_dir / f'dnn_alpha_{a:.1f}.pt'
        pm = PilotModel(a, cfg)
        if args.reuse_dnn and path.exists():
            ck = torch.load(path)
            net = ChannelDNN(2 * cfg.Q + 1, 2 * len(cfg.delays), cfg.hidden)
            net.load_state_dict(ck['state']); info = ck['info']
        else:
            net, info = train_alpha(a, cfg, cfg.seed + 100 + k, log=log)
            torch.save({'state': net.state_dict(), 'info': info}, path)
        dnns[a] = DNNEstimator(pm, net)
        infos.append(info)
        log(f'  alpha {a:.1f}: {info["epochs_run"]} epochs, held-out test MSE {info["test_mse"]:.5f}')
    (out / 'dnn_training.json').write_text(json.dumps(infos, indent=1))
    plots.fig_training(infos, fig_dir)

    log('[4/8] Channel-estimation NMSE with and without DL')
    est_rows = ex.exp_estimation(cfg, dnns, rng(2))
    write_csv(est_rows, out / 'channel_estimation_nmse.csv')
    plots.fig_estimation(est_rows, cfg, fig_dir)

    log('[5/8] Detected-symbol MSE without DL')
    mse_rows = ex.exp_symbol_mse(cfg, rng(3))
    write_csv(mse_rows, out / 'symbol_mse_without_dl.csv')
    plots.fig_symbol_mse(mse_rows, cfg, fig_dir)

    log('[6/8] Spectral efficiency')
    cap_rows = ex.exp_capacity(cfg, rng(4))
    write_csv(cap_rows, out / 'spectral_efficiency.csv')
    plots.fig_capacity(cap_rows, cfg, fig_dir)

    log('[7/8] mMIMO ZF beamforming and dynamic VQ codebook')
    mimo_rows = ex.exp_mmimo(cfg, rng(5))
    vq_rows = ex.exp_vq(cfg, rng(6))
    write_csv(mimo_rows, out / 'mmimo_zf.csv')
    write_csv(vq_rows, out / 'vq_codebook.csv')
    plots.fig_mimo_vq(mimo_rows, vq_rows, cfg, fig_dir)

    log('[8/8] Algorithm 1 closed-loop adaptive selection')
    err_tab = ex.error_table(est_rows, cfg.m_fading)
    ad_rows, mode_rows = ex.exp_adaptive(cfg, dnns, err_tab, rng(7), log=log)
    write_csv(ad_rows, out / 'adaptive_selection.csv')
    write_csv(mode_rows, out / 'adaptive_mode_usage.csv')
    plots.fig_adaptive(ad_rows, mode_rows, cfg, fig_dir)

    summary['runtime_s'] = round(time.time() - t0, 1)
    summary['dnn'] = [{k: v for k, v in i.items() if k != 'history'} for i in infos]
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    log(f'Done in {summary["runtime_s"]} s. Results: {out}')


if __name__ == '__main__':
    main()
