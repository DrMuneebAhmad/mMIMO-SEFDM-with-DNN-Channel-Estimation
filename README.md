# Adaptive mMIMO-SEFDM with DNN Channel Estimation

A Python simulation of the ideas in:

M. Ahmad, M. S. Sarwar, and S. Y. Shin, “Deep-Learning-Assisted Channel Estimation for Adaptive Parameter Selection in mMIMO-SEFDM,” *IEEE Internet of Things Journal*, vol. 12, no. 13, pp. 24174–24184, 2025. DOI: [10.1109/JIOT.2025.3554763](https://doi.org/10.1109/JIOT.2025.3554763).

The goal is to **understand the paper's mechanism**, not to reproduce its exact numbers. The pipeline is:

1. SEFDM compression creates ICI.
2. A DNN estimates the channel despite the ICI.
3. The estimate is vector-quantised and fed back.
4. The transmitter chooses the compression factor α and the modulation order M (Algorithm 1).

Every step is simulated and measured on held-out data. The original MATLAB demo is kept unchanged in `legacy/`.

## Quick start

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests        # 11 correctness checks (about 15 s)
python run_all.py --quick        # smoke run, about 1.5 min
python run_all.py                # full run, about 10.5 min on 2 CPU cores (DNN training included)
python run_all.py --reuse-dnn    # reuse models/dnn_alpha_*.pt, about 3 min
```

All results are written to `results/`: CSV tables, `config.json`, `run_log.txt`, `summary.json`, and figures as PNG and PDF in `results/figures/`. Seeds are fixed, so the same command reproduces the same numbers. Tested with Python 3.13, NumPy 2.5, SciPy 1.18, Matplotlib 3.11 and PyTorch 2.15 on CPU. No MATLAB toolbox is needed.

## What changed relative to the base code

| Paper element | Base code (`legacy/`) | This version |
|---|---|---|
| Channel | Flat, single-tap block fading | Frequency-selective Nakagami-m multipath (4 taps, CP of 20 %), so multipath adds to the ICI as the paper describes |
| Modulations | 4-QAM, 16-QAM | QPSK, **8-QAM**, 16-QAM (the paper's three) |
| Subcarrier correlation | Gram matrix only | Paper eq. (10) closed form, verified against F^H F; ICI power σ_i²; power spectra (Fig. 2) |
| **DNN channel estimation** | Absent (LS + Monte Carlo thresholds) | Fully connected DNN 128-1024-512-256-128, ReLU, Adam (lr 1e-3), batch 128, ≤ 50 epochs, early stopping, **one network per α**, 432,000 samples split 80/10/10, m ∈ {0.3, 0.4, 0.5} |
| Linear references | LS | Conventional ICI-ignorant LS and MMSE (the paper's “W/O DL”), plus model-aware LS and LMMSE as an honest bound |
| **CSI feedback** | 8-bit scalar SNR | 8-bit **vector quantisation per channel element**, k-means-initialised codebook, **dynamically updated** (Algorithm 1, lines 7 and 21) |
| Mode decision | Fixed SNR thresholds | Per-mode SER prediction from the fed-back channel, with the CSI error added to the noise as in **eq. (15)**; highest-SE mode meeting θ |
| Closed loop | Independent decisions | Iterative: each pilot block is sent with the α chosen in the previous frame (Algorithm 1, lines 15–21) |
| mMIMO | Not modelled | Downlink **ZF beamforming**, M up to 128 antennas, K = 8 users, TDD uplink pilot estimation |
| Spectral efficiency | Nominal loading | Paper eq. (14) style **and** ICI-aware values (optimal and linear receivers) |
| Robustness | — | Unit tests, config file, `--quick` mode, CSV and JSON outputs, run log |

## System settings

| Setting | Value | Paper |
|---|---|---|
| Subcarriers per SEFDM block N | 16 | 512 (scaled down for CPU Monte Carlo) |
| Time samples Q (oversampling 4) / CP | 64 / 13 (20 %) | CP 20 % |
| α | 1 (OFDM), 0.9, 0.8, 0.7 | same |
| Channel | 4 taps, delays 0–3 samples, PDP 0/−3/−6/−9 dB, Nakagami-m, uniform phase | Nakagami-m |
| m in evaluation / DNN training | 0.5 / {0.3, 0.4, 0.5} | same |
| Frame | 1 pilot block + 10 data blocks, block fading | — |
| Detector | LMMSE with bias removal and nearest-point slicing | — |
| SER threshold θ | 0.01 | value not given |
| VQ feedback | 8 bits per complex tap (4 taps = 32 bits), update rate 0.02 | 8 bits per antenna element |
| mMIMO | M = 8…128, K = 8, ZF | M = 128, ZF |

Spectral efficiency uses bandwidth B·T = α(N−1)+1 tone widths. In the adaptive experiment (Fig. 5) it also charges the CP time and the pilot block.

## How the DNN is set up

- **Input:** the received pilot block (real and imaginary parts of 64 samples) plus the known noise level.
- **Output:** the 4 complex Nakagami-m taps, i.e. the fading coefficients of eq. (8).
- **Model:** 839,824 parameters. Early stopping ended training after 19, 16, 14 and 13 epochs for α = 1, 0.9, 0.8 and 0.7.

Three design choices matter, each found by testing:

1. **Taps, not subcarrier values.** For α < 1 the 16 subcarrier values do not determine the SEFDM effective matrix C_h F_α. Converting them back to taps is badly conditioned (cond(D) = 107 to 338). The network therefore outputs taps directly.
2. **SNR-weighted loss.** Plain MSE (eq. 8) lets the low-SNR samples dominate the loss. The network then levelled off at about −26 dB NMSE at 30 dB SNR, against −37 dB for the bound. Weighting each sample by 1/√(N0 + 10⁻³·⁵) brings it to −31 to −34 dB at 30 dB, at little cost at lower SNR.
3. **Linear bypass.** A linear layer in parallel with the MLP represents the linear part of the mapping exactly.

## Results (full run, all simulated in this package)

### Fig. 2 — ICI from compression (`fig2_ici_and_spectrum.png`)

| α | Mean ICI power σ_i² | Smallest eigenvalue of F^H F | Condition number |
|---:|---:|---:|---:|
| 1.0 | 0 | 1 | 1 |
| 0.9 | 0.081 (−10.9 dB) | 5.6×10⁻² | 20 |
| 0.8 | 0.206 (−6.9 dB) | 5.9×10⁻⁴ | 2.1×10³ |
| 0.7 | 0.367 (−4.4 dB) | 3.7×10⁻⁶ | 3.9×10⁵ |

The band narrows as α falls. The price is rapidly growing ICI and an increasingly ill-conditioned signal set.

### Fig. 3 — SER of OFDM vs SEFDM (`fig3_ser_ofdm_vs_sefdm.png`; perfect CSI, m = 0.5)

| Eb/N0 = 20 dB | QPSK | 8-QAM | 16-QAM |
|---|---:|---:|---:|
| OFDM (α = 1) | 6.4×10⁻³ | 1.5×10⁻² | 2.2×10⁻² |
| α = 0.9 | 5.9×10⁻³ | 1.7×10⁻² | 2.7×10⁻² |
| α = 0.8 | 1.4×10⁻² | 9.4×10⁻² | 0.18 |
| α = 0.7 | 5.1×10⁻² | 0.23 | 0.37 |

At 10 % compression, QPSK is indistinguishable from OFDM, as the paper reports. Higher orders and more compression degrade steeply, which is the paper's central observation. With θ = 0.01 and Eb/N0 up to 26 dB, α = 0.9 admits all three modulations and α = 0.8 admits only QPSK (from 22 dB); **α = 0.7 never meets θ**, even with QPSK.

### Fig. 4(b) — channel estimation with and without DL (`fig4b_channel_estimation_nmse.png`)

NMSE at the subcarriers (dB), test channels with m ∈ {0.3, 0.4, 0.5}:

| α, pilot SNR | Conventional MMSE (W/O DL) | DNN (proposed) | Model-aware LMMSE (bound) |
|---|---:|---:|---:|
| 0.9, 20 dB | −17.1 | −26.4 | −27.4 |
| 0.8, 20 dB | −9.2 | −26.9 | −27.3 |
| 0.7, 20 dB | −7.3 | −27.3 | −27.8 |
| 0.8, 30 dB | −8.9 | −33.2 | −37.2 |
| 0.7, 0 dB | −8.0 | −9.4 | −9.8 |

The conventional MMSE hits an **ICI error floor** that gets worse as compression increases. The DNN removes the floor and stays within about 1 dB of the linear bound up to 20 dB (0.4–0.5 dB for α = 0.8 and 0.7), but it is 3–6 dB worse at 30 dB.

### Fig. 4(a) — detected-symbol MSE without DL (`fig4a_symbol_mse_without_dl.png`)

With the conventional channel estimate, SEFDM symbol MSE stops improving and even rises at high SNR. For QPSK at 26 dB it is 0.63 for α = 0.8, against 0.004 for OFDM. As N0 shrinks, the MMSE smoother trusts the ICI-biased LS values more. This is exactly the failure that motivates DL-based estimation.

### Fig. 4(c) — spectral efficiency (`fig4c_spectral_efficiency.png`; bit/s/Hz, perfect CSI)

| SNR 30 dB | Paper eq. (14) style (ICI ignored) | ICI included, optimal receiver | ICI included, LMMSE receiver |
|---|---:|---:|---:|
| OFDM | 8.95 | 8.95 | 8.95 |
| α = 0.9 | 9.88 | 9.69 | 8.80 |
| α = 0.8 | 11.01 | 10.10 | 5.95 |
| α = 0.7 | 12.44 | 10.46 | 4.82 |

SEFDM's spectral-efficiency gain is real with an optimal (joint) detector. It is overstated when ICI is ignored, and it **disappears with a linear receiver**: every α < 1 falls below OFDM from about 4–6 dB upwards, by a large margin for α ≤ 0.8.

### Fig. 5 and 6 — Algorithm 1 closed loop (`fig5_adaptive_selection.png`, `fig6_mode_usage.png`)

4,000 independent fading frames per point, m = 0.5, θ = 0.01. When no mode meets θ, the controller sends OFDM-QPSK.

| Average SNR | Adaptive OFDM (DNN CSI) | **Joint α/M, DNN CSI + VQ (proposed)** | Joint α/M, conventional CSI (W/O DL) | Joint α/M, perfect CSI |
|---:|---:|---:|---:|---:|
| 15 dB | 1.86 | **1.92** | 1.88 | 2.00 |
| 20 dB | 2.29 | **2.42** | 2.23 | 2.52 |
| 25 dB | 2.62 | **2.84** | 2.43 | 2.95 |
| 30 dB | 2.80 | **3.09** | 2.52 | 3.18 |

Values are mean spectral efficiency in bit/s/Hz, including CP and pilot overhead. The 95 % confidence half-width is about ±0.02. Fixed OFDM-QPSK gives 1.51 bit/s/Hz.

SER on the frames that met θ:

| Average SNR | Adaptive OFDM | Proposed | W/O DL | Perfect CSI |
|---:|---:|---:|---:|---:|
| 20 dB | 2.8×10⁻³ | 4.6×10⁻³ | 7.0×10⁻³ | 3.2×10⁻³ |
| 30 dB | 1.2×10⁻³ | 2.3×10⁻³ | **4.0×10⁻²** (violates θ) | 0.9×10⁻³ |

- The proposed joint adaptation beats adaptive OFDM by 5.5 %, 8.5 % and 10.2 % at 20, 25 and 30 dB, and keeps every admitted frame below θ.
- Without DL, the joint scheme is *worse than adaptive OFDM* from 20 dB upwards and **breaks the reliability target** at 25–30 dB. The ICI-biased estimate makes the transmitter over-compress.
- The DNN reaches 97 % of the perfect-CSI spectral efficiency at 30 dB.
- A model-aware LMMSE estimator does as well as the DNN (3.15 bit/s/Hz at 30 dB). What matters is knowing about the ICI, not deep learning as such.
- The controller uses OFDM-QPSK at low SNR and moves to α = 0.9 as SNR grows (80 % of frames are α = 0.9 with 16-QAM at 30 dB). α = 0.8 with QPSK is used in 3 % of frames at 30 dB, and α = 0.7 never above 2 %.

### Fig. 7 — mMIMO ZF and dynamic VQ (`fig7_mmimo_zf_and_vq.png`)

- **ZF beamforming, K = 8, total SNR 10 dB.** With M = 128 the mean per-user SINR is 21.8 dB, matching the array-gain theory value of 21.8 dB. The gain's coefficient of variation falls from 1.12 (M = 8) to 0.13: channel hardening. Uplink pilots at 0 dB cost 3.3 dB.
- **Dynamic codebook.** When the codebook was built for a different channel (m = 2, channel m = 0.3), the dynamic update lowers the quantisation MSE from −12.8 dB to −16.8 dB (mean of the last 100 rounds). In the matched case both reach −19.7 dB.

## Paper vs this simulation — review

**Reproduced qualitatively**

- SER worsens with both compression and modulation order. 10 % compression is almost free for QPSK (Fig. 3).
- Without DL, SEFDM channel estimation degrades at α < 1, and DL-based estimation fixes it (Fig. 4b).
- Adaptive α/M selection driven by DNN CSI feedback beats adaptive OFDM in spectral efficiency at equal reliability (Fig. 5).
- Poor CSI pushes the choice towards α → 1 and low M (Algorithm 1, step 2; Fig. 6).

**Not reproduced, or needing caution**

1. **α = 0.7 with QPSK does not meet the threshold** here. The paper's Fig. 3(c) says it does. With linear detection, the α = 0.7 signal set is too ill-conditioned (condition number 3.9×10⁵). Reaching the paper's curves would need a nonlinear or iterative SEFDM detector, which the paper does not describe.
2. **SER levels.** The paper's curves reach 10⁻⁵–10⁻⁶ at about 20 dB. That is AWGN-like behaviour, consistent with a hardened channel after 128-antenna ZF (Fig. 7a), not with Nakagami m = 0.5 fading on each link. Our link-level SER keeps the fading, so it sits around 10⁻²–10⁻³.
3. **“DNN outperforms MMSE”** holds only against the ICI-ignorant MMSE. An ICI-aware LMMSE is about as good: in the tap domain the DNN is 0.2–0.4 dB better at 10–20 dB (the non-Gaussian Nakagami prior helps a nonlinear estimator), but 1.6–2 dB worse at 30 dB.
4. **Spectral efficiency (Fig. 4c)** grows as 1/α only when ICI is ignored. With a linear receiver, every α < 1 gives *less* spectral efficiency than OFDM above about 4–6 dB.
5. **Text issues in the paper:**
   - Section III-A says compression “increases the Euclidean distance”. It reduces it.
   - Nakagami-m is defined for m ≥ 0.5. m = 1 is Rayleigh, and m = 0.5 (one-sided Gaussian) is *more* severe than Rayleigh. The paper's “0 ≤ m ≤ 1” and “m ≤ 0.5 indicates Rayleigh” are inaccurate. The values m = 0.3 and 0.4 can be generated with the gamma law, as done here, but lie outside the standard definition.
   - The Fig. 3 legends pair each α with a different m (0.5, 0.4, 0.3), while the text says m = 0.5.
   - The DNN is described as “L = 5 layers” but five hidden sizes are listed. Here they are used as the hidden widths.

## Limitations

- N = 16 instead of 512 subcarriers. The link-level study is one user's effective link, and mMIMO-ZF is studied separately.
- Feedback is instantaneous and error-free. There is no mobility, channel ageing or channel coding.
- The DNN uses pilots only; the paper also mentions data signals.
- The SER prediction assumes Gaussian residual interference after LMMSE.
- Results hold for this controlled channel law. Confidence intervals cover channel sampling, not retraining variation.

## Files

| Path | Contents |
|---|---|
| `run_all.py` | Runs all experiments and writes `results/` |
| `sefdm/config.py` | All parameters, plus `quick_config()` |
| `sefdm/waveform.py` | F_α, eq. (10), ICI, PSD, QAM alphabets, exact SER formula, spectral-efficiency convention |
| `sefdm/channel.py` | Nakagami-m multipath, CP / circular channel, frequency response |
| `sefdm/receiver.py` | LMMSE detection and post-detection SINR |
| `sefdm/estimators.py` | Pilot model; conventional and model-aware estimators |
| `sefdm/dnn.py` | DNN, dataset generation, training with early stopping |
| `sefdm/feedback.py` | 8-bit per-element dynamic VQ codebook |
| `sefdm/adaptive.py` | Algorithm 1 mode prediction and selection (eq. 15) |
| `sefdm/mmimo.py` | Downlink ZF beamforming with TDD pilot CSI |
| `sefdm/experiments.py` | Every experiment (Fig. 2–7) |
| `sefdm/plots.py` | Figures |
| `tests/test_core.py` | 11 checks: orthogonality, eq. (10), SER formula vs Monte Carlo, Nakagami power, exact noiseless estimation and detection, SINR prediction vs simulation, frequency/tap MMSE equivalence, VQ |
| `models/` | The four trained DNNs, used with `--reuse-dnn` |
| `results/` | CSVs, figures, logs from the full run |
| `legacy/` | Original base code and README, unchanged |
