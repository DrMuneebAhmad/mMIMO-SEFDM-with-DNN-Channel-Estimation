"""Simulation configuration (all experiments read from one Config object)."""
from dataclasses import dataclass, asdict, replace
import json
import numpy as np


@dataclass(frozen=True)
class Config:
    # --- SEFDM block (scaled-down version of the paper's 512-subcarrier system) ---
    N: int = 16                      # subcarriers per SEFDM block
    Q: int = 64                      # time samples per block (oversampling rho = Q/N = 4)
    cp: int = 13                     # cyclic prefix, 20 % of Q as in the paper
    alphas: tuple = (1.0, 0.9, 0.8, 0.7)   # alpha = 1 is OFDM; 10/20/30 % compression
    orders: tuple = (4, 8, 16)       # QPSK, 8-QAM (4x2 rectangular), 16-QAM
    # --- Frequency-selective Nakagami-m channel ---
    delays: tuple = (0, 1, 2, 3)     # tap delays in samples (all inside the CP)
    pdp_db: tuple = (0.0, -3.0, -6.0, -9.0)
    m_fading: float = 0.5            # paper: m = 0.5 for the performance evaluation
    m_train: tuple = (0.3, 0.4, 0.5) # paper: DNN dataset uses m = 0.3, 0.4, 0.5
    # --- Frame / adaptation ---
    data_blocks: int = 10            # data SEFDM blocks per pilot block (frame = 1 pilot + S data)
    ser_target: float = 1e-2         # SER threshold theta of Algorithm 1
    fallback: bool = True            # no feasible mode -> most robust mode (False: outage, nothing sent)
    vq_bits: int = 8                 # 8 bits per channel element (paper: 8 bits per antenna element)
    vq_eta: float = 0.02             # dynamic codebook update rate
    # --- DNN (paper Section II-A / IV) ---
    dnn_samples_per_alpha: int = 108_000   # 4 alphas x 108k = 432,000 samples as in the paper
    hidden: tuple = (128, 1024, 512, 256, 128)
    batch: int = 128
    lr: float = 1e-3
    epochs: int = 50
    patience: int = 5
    train_snr_db: tuple = (0.0, 30.0)
    # --- Monte Carlo sizes ---
    ser_blocks: int = 20_000
    ser_ebn0_db: tuple = tuple(range(0, 27, 2))
    est_test_per_snr: int = 4_000
    est_snr_db: tuple = tuple(range(0, 31, 5))
    mse_blocks: int = 5_000
    cap_frames: int = 4_000
    cap_snr_db: tuple = tuple(range(0, 31, 2))
    adapt_lanes: int = 400
    adapt_steps: int = 10
    adapt_snr_db: tuple = tuple(range(0, 31, 5))
    mimo_M: tuple = (8, 16, 32, 64, 128)
    mimo_K: int = 8
    mimo_trials: int = 2_000
    seed: int = 2025

    def pdp(self):
        p = 10 ** (np.asarray(self.pdp_db) / 10)
        return p / p.sum()

    def to_json(self):
        return json.dumps(asdict(self), indent=2)


def quick_config():
    """Small sizes for a fast smoke run (a few minutes)."""
    return replace(Config(), dnn_samples_per_alpha=12_000, epochs=8, ser_blocks=2_000,
                   est_test_per_snr=600, mse_blocks=800, cap_frames=600,
                   adapt_lanes=100, adapt_steps=4, mimo_trials=300)
