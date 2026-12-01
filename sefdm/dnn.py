"""DNN-based SEFDM channel estimation (paper Section II-A).

* Fully connected network, ReLU, hidden widths 128-1024-512-256-128 (paper's list of layer sizes).
* Input: received pilot block (real and imaginary parts of the Q samples) plus the known noise level.
* Output: the L Nakagami-m channel taps (real and imaginary parts), i.e. the fading coefficients of
  eq. (8). For alpha < 1 the detector needs the taps, not only the response at the subcarriers.
* Loss: MSE between true and estimated channel (paper eq. 8). Adam, lr 1e-3, batch 128,
  up to 50 epochs, early stopping on the validation loss. One network per alpha (paper).
* Dataset: m in {0.3, 0.4, 0.5}, pilot SNR uniform in [0, 30] dB, split 80/10/10.
* Improvement over a plain MSE: the loss weights each sample by 1/sqrt(N0 + N0_floor), so the high-SNR
  samples (small errors) are not swamped by the low-SNR ones. Plain eq. (8) MSE: weighted=False.
* A linear bypass layer (input -> output) runs in parallel with the MLP. It lets the network
  represent the linear part of the mapping exactly, so it does not hit a regression-precision floor
  at high SNR. Set bypass=False for the plain MLP.
"""
import time
import numpy as np
import torch
import torch.nn as nn
from .channel import nakagami_taps
from .estimators import PilotModel

SNR_SCALE = 30.0


class ChannelDNN(nn.Module):
    def __init__(self, n_in, n_out, hidden, bypass=True):
        super().__init__()
        layers, d = [], n_in
        for w in hidden:
            layers += [nn.Linear(d, w), nn.ReLU()]
            d = w
        layers.append(nn.Linear(d, n_out))
        self.mlp = nn.Sequential(*layers)
        self.bypass = nn.Linear(n_in, n_out, bias=False) if bypass else None

    def forward(self, x):
        out = self.mlp(x)
        return out + self.bypass(x) if self.bypass is not None else out


def features(y, snr_db):
    snr = np.broadcast_to(np.asarray(snr_db, float), (y.shape[0],))
    return np.concatenate([y.real, y.imag, (snr / SNR_SCALE)[:, None]], 1).astype(np.float32)


def make_dataset(pm, n, rng, cfg):
    m = rng.choice(cfg.m_train, n)
    snr_db = rng.uniform(*cfg.train_snr_db, n)
    h = nakagami_taps(rng, n, m, cfg.pdp())
    y = pm.receive(h, 10 ** (-snr_db / 10), rng)
    return features(y, snr_db), np.concatenate([h.real, h.imag], 1).astype(np.float32)


class DNNEstimator:
    def __init__(self, pm, net):
        self.pm, self.net = pm, net.eval()

    def __call__(self, y, N0):
        snr_db = -10 * np.log10(np.broadcast_to(np.asarray(N0, float), (y.shape[0],)))
        with torch.no_grad():
            out = self.net(torch.from_numpy(features(y, snr_db))).numpy().astype(float)
        L = out.shape[1] // 2
        return out[:, :L] + 1j * out[:, L:]


def sample_weights(X, floor_db=35.0):
    """Weight 1/sqrt(N0 + N0_floor): a compromise between plain MSE (low SNR dominates) and equal-dB weighting."""
    n0 = 10 ** (-X[:, -1] * SNR_SCALE / 10)
    w = 1.0 / np.sqrt(n0 + 10 ** (-floor_db / 10))
    return (w / w.mean()).astype(np.float32)


def train_alpha(alpha, cfg, seed, log=print, bypass=True, weighted=True):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    pm = PilotModel(alpha, cfg)
    X, Y = make_dataset(pm, cfg.dnn_samples_per_alpha, rng, cfg)
    n_tr, n_va = int(.8 * len(X)), int(.1 * len(X))
    Xtr, Ytr = torch.from_numpy(X[:n_tr]), torch.from_numpy(Y[:n_tr])
    Xva, Yva = torch.from_numpy(X[n_tr:n_tr + n_va]), torch.from_numpy(Y[n_tr:n_tr + n_va])
    Xte, Yte = torch.from_numpy(X[n_tr + n_va:]), torch.from_numpy(Y[n_tr + n_va:])
    W = torch.from_numpy(sample_weights(X) if weighted else np.ones(len(X), np.float32))
    Wtr, Wva = W[:n_tr], W[n_tr:n_tr + n_va]

    def wloss(pred, target, w):
        return (((pred - target) ** 2).mean(1) * w).mean()

    net = ChannelDNN(X.shape[1], Y.shape[1], cfg.hidden, bypass)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    best, best_state, wait, hist = np.inf, None, 0, []
    t0 = time.time()
    for ep in range(1, cfg.epochs + 1):
        net.train()
        perm = torch.randperm(n_tr)
        tot = 0.0
        for i in range(0, n_tr, cfg.batch):
            b = perm[i:i + cfg.batch]
            loss = wloss(net(Xtr[b]), Ytr[b], Wtr[b])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        net.eval()
        with torch.no_grad():
            va = wloss(net(Xva), Yva, Wva).item()
        hist.append({'epoch': ep, 'train_loss': tot / n_tr, 'val_loss': va})
        if va < best - 1e-7:
            best, wait = va, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
        log(f'  alpha={alpha:.1f} epoch {ep:2d} train {tot / n_tr:.5f} val {va:.5f} ({time.time() - t0:.0f}s)')
        if wait >= cfg.patience:
            log(f'  early stop at epoch {ep}')
            break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        te = nn.functional.mse_loss(net(Xte), Yte).item()
    return net, {'alpha': alpha, 'history': hist, 'best_val_loss': best, 'test_mse': te, 'weighted_loss': weighted,
                 'epochs_run': len(hist), 'n_train': n_tr, 'n_val': n_va, 'n_test': len(Xte)}
