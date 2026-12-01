# Adaptive Compression and Modulation for SEFDM

This focused demonstration isolates channel-adaptive selection of the SEFDM compression factor and QAM order. It is inspired by:

M. Ahmad, M. S. Sarwar, and S. Y. Shin, “Deep-Learning-Assisted Channel Estimation for Adaptive Parameter Selection in mMIMO-SEFDM,” *IEEE Internet of Things Journal*, vol. 12, no. 13, pp. 24174–24184, 2025. DOI: [10.1109/JIOT.2025.3554763](https://doi.org/10.1109/JIOT.2025.3554763).

The published paper's abstract and its public author preprint were consulted. The preprint is titled [“Enhancing mMIMO-SEFDM System through Deep Learning-Based Channel Estimation and Adaptive Parameter Selection”](https://doi.org/10.36227/techrxiv.172262850.03634715/v1), dated August 2024. The preprint and final publication can differ in exposition and numbering.

The code is newly written. The receiver obtains CSI using pilot-based LS estimation, and a calibrated controller adapts compression and modulation. This isolates the parameter-selection concept. It does not reproduce the paper's DNN, original MATLAB program, full massive-MIMO system, vector CSI feedback, or published numerical gains. There is no neural-network training or labeled learning dataset in this particular demonstration; the offline stage estimates symbol-error curves and operating thresholds by Monte Carlo simulation.

## Two results

1. Conditional SER versus received Es/N0 for 4-QAM and 16-QAM, at alpha values 1, 0.9, 0.8, and 0.7. This shows the ICI/error cost of compression with the same detector, pilot budget, and mean transmitted energy.
2. Nominal data loading and held-out SER under flat block Nakagami-m fading, comparing adaptive OFDM, fixed-compression SEFDM with adaptive modulation, joint adaptation, and an exact-selection-CSI reference.

The controller selects the highest nominal loading among admissible modes. If no mode meets its calibrated threshold, it declares an outage. Outages contribute zero loading and are excluded from the SER denominator because no data are transmitted. Their frequency is separately recorded in the CSV output.

## Run

In MATLAB, use this folder as the current folder:

```matlab
out = adaptive_sefdm_demo;
```

The default uses 20,000 calibration blocks per mode/SNR point and 60,000 independent fading test blocks at each average SNR. It writes numerical results and CSV tables in `results` and creates PNG/PDF/FIG plots. A shorter numerical check is:

```matlab
out = adaptive_sefdm_demo(5000, 5000, false);
```

Shorter calibration uses a wider statistical margin and can change selected thresholds. Some aggressive modes may become inadmissible. The reference table below uses the full default sizes.

The numerical MATLAB-compatible code was executed in GNU Octave 9.4.0. Native MATLAB execution and MATLAB graphics were not tested. Base MATLAB operations are used, without specialized toolboxes. In particular, the chosen m=0.5 channel can be generated from the absolute value of an ordinary standard normal variate, avoiding a gamma-distribution toolbox.

After the MATLAB run, independently verify the detector and fading results and regenerate Python previews:

```bash
python -m pip install numpy==2.3.5 scipy==1.17.0 matplotlib==3.10.8
python verify_and_plot.py
```

The Python program is an independent verification/plotting program. It reads the generated MATLAB result and fixture files; it does not replace the initial calibration run. It simulates 18,000 additional independent fading blocks with a direct sample-domain detector and writes its checks to `validation` and figures to `figures`. Its default verification compares against the full default-size MATLAB run; shortening that run can change thresholds and the statistical checks.

## Settings

| Parameter | Value |
|---|---|
| Effective link | One flat scalar block-fading link |
| SEFDM carriers K | 8 |
| Time samples Q per multicarrier data block | 64 |
| Compression candidates | 1, 0.9, 0.8, 0.7 |
| Modulation candidates | Square 4-QAM and 16-QAM, unit mean symbol energy |
| Transmit mean data-block energy | K = 8 for every mode |
| Channel sounding | 32 independent unit-energy scalar pilot observations |
| LS channel-error variance | N0/32 |
| Receiver | LMMSE followed by diagonal gain normalization and nearest-QAM slicing |
| SER design target | 0.05 |
| Calibration received Es/N0 | 0:1:36 dB |
| Calibration blocks per mode and SNR | 20,000 |
| Calibration joint failure-probability budget | 0.01 across all mode/SNR grid points |
| Channel magnitude law in fading test | Nakagami-m, m=0.5, unit mean power |
| Channel phase | Uniform on 0 to 2 pi |
| Mean Es/N0 in fading test | 0:5:30 dB |
| Fading test blocks | 60,000 per mean SNR |
| Pilot confidence-disk failure probability | 0.01 |
| Feedback | 8-bit scalar SNR quantization, downward steps of 0.25 dB |
| Feedback representable range | -20 to 43.75 dB |
| Calibration/test random seeds | 41001 / 41002 |
| Independent Python test seed | 41003 |

The link is constant over sounding and its following data block. Feedback is instantaneous and error-free after quantization. No mobility, CSI ageing, frequency-selective channel, array gain, channel coding, CRC, or retransmission is simulated. Pilot and feedback time overhead are excluded from the reported nominal data loading.

## Waveform, energy, and receiver

For alpha in the candidate set, the sampled modulation matrix is

$$
F_\alpha[q,k]=\frac{1}{\sqrt Q}\exp\left(j\frac{2\pi\alpha qk}{Q}\right),
\quad q=0,\ldots,Q-1,\quad k=0,\ldots,K-1.
$$

The transmitted vector is $x=F_\alpha s$. Each symbol has unit mean energy, so $\mathbb E\|x\|^2=K$ for every alpha and modulation order. Individual random blocks are not renormalized using their realized energy.

The received time samples satisfy $y=hF_\alpha s+n$, with $n\sim\mathcal{CN}(0,N_0I_Q)$. Here Es=1, so the plotted SNR is Es/N0 per QAM symbol; the mean SNR per time sample is K/Q times this value. The same normalized time-domain noise samples are reused across schemes and SNR points, with the appropriate N0 scaling.

The Gram matrix is $C_\alpha=F_\alpha^HF_\alpha$. At alpha=1 it is the identity. Compression introduces off-diagonal correlation and degrades its conditioning. At the chosen settings, the smallest eigenvalue is approximately 1, 0.3525, 0.06359, and 0.007072 for alpha 1, 0.9, 0.8, and 0.7. A linear receiver consequently faces stronger interference/noise-enhancement trade-offs at lower alpha.

The receiver forms the LMMSE estimate using its pilot estimate $\widehat h$:

$$
\widetilde s=(|\widehat h|^2C_\alpha+N_0I)^{-1}\widehat h^*F_\alpha^Hy.
$$

Each stream is divided by its estimated diagonal response before QAM slicing. This removes LMMSE shrinkage from the constellation scale, which matters for 16-QAM decision boundaries.

Matched-filter noise has covariance $N_0C_\alpha$ and is not assumed white after correlation. The MATLAB implementation evaluates the same sufficient statistics in the eigenbasis of C. Its noise is obtained from the actual shared time-sample noise through $U^HF_\alpha^Hn$. The independent Python implementation constructs the complete time-domain received vector and directly solves the matrix equations.

## CSI, feedback, and adaptive selection

For Np=32 unit-energy pilot observations, LS gives

$$
\widehat h=h+e,\qquad e\sim\mathcal{CN}(0,N_0/N_p).
$$

The controller uses a conservative channel-amplitude estimate

$$
r=\sqrt{-\ln(\delta)N_0/N_p},\qquad
\gamma_{\rm lower}=\frac{\max(|\widehat h|-r,0)^2}{N_0},\qquad\delta=0.01.
$$

The error lies within the radius-r disk with probability 0.99 under the stated noise model. The lower-SNR estimate is converted to dB and quantized downward on a 256-level grid. Very low values saturate at -20 dB, below every admission threshold, so that saturation does not admit a low-SNR mode. High values saturate at 43.75 dB. This is a scalar SNR feedback design, distinct from the paper's vector channel quantization.

For each candidate mode, calibration simulates unit channel gain with noisy LS CSI at each received Es/N0. For fixed true SNR, rotating a scalar channel does not alter this error distribution because the observation noise is proper complex Gaussian.

Each independent calibration block contributes its fraction of erroneous symbols, bounded between zero and one. With G=37 SNR points, L=8 modes, B=20,000 blocks, and calibration failure budget delta_cal=0.01, the one-sided Hoeffding margin is

$$
\epsilon=\sqrt{\frac{\ln(GL/\delta_{\rm cal})}{2B}}\simeq0.01604.
$$

The admission threshold is the lowest SNR grid point whose empirical SER plus this margin is at most 0.05, with the same condition satisfied at every higher grid point. This is Monte Carlo operating-point calibration rather than neural training. The margin covers the finite calibration grid under its model; it does not establish a per-block reliability guarantee for the adaptive fading experiment. Actual held-out SER and outage are measured separately.

The resulting full-size thresholds are:

| Alpha | 4-QAM threshold | 16-QAM threshold |
|---:|---:|---:|
| 1.0 | 7 dB | 15 dB |
| 0.9 | 8 dB | 15 dB |
| 0.8 | 9 dB | 19 dB |
| 0.7 | 14 dB | 28 dB |

At every test block the controller selects the candidate with the greatest nominal loading whose threshold is no greater than the feedback SNR. The fading test uses independent channels, symbols, and noise. No true test channel or decoded test errors are used by the pilot-based controller.

For example, feedback values of 9, 15, and 28 dB select alpha=0.8 with 4-QAM, alpha=0.9 with 16-QAM, and alpha=0.7 with 16-QAM, respectively. Compression need not increase monotonically with channel quality: when the controller raises the modulation order, it can temporarily use less compression to satisfy the same reliability rule.

## What nominal loading means

For this finite-carrier demonstration, define an allocation-bandwidth convention

$$
B_{\rm alloc}T=1+\alpha(K-1),\qquad
\eta_{\rm nominal}=\frac{K\log_2M}{1+\alpha(K-1)}.
$$

This includes one tone-width beyond the compressed center-frequency span. It is an explicit nominal allocation measure, not a measured 99%-power bandwidth: rectangular finite-duration tones have sidelobes. Compression reduces allocated bandwidth at fixed symbol duration and number of data symbols. It does not by itself increase the raw number of bits transmitted per second at a fixed modulation order.

The mean nominal loading averages over every fading block, using zero during outages. It excludes pilot/feedback overhead and decoding errors, and is not Shannon capacity, coded goodput, or delivered application throughput. An additional `correct_block_loading` field counts loading only when every data symbol in the simulated block is correct; it remains a simulation proxy without a modeled CRC or retransmission protocol.

The pilot-CSI joint controller searches a superset of the modes available to either restricted controller, using the same feedback and admission rule. Its nominal objective therefore cannot be lower than those restricted objectives for identical observations. The empirical reliability and outage checks are essential to interpreting this increase; the nominal increase alone is not evidence of better error performance.

The exact-selection-CSI reference uses true SNR for the mode decision but retains the same noisy LS estimate at the receiver. It isolates the effect of perfect selection information. It is neither the original DNN nor a genie-aided data decoder.

## Held-out results and interpretation

| Mean Es/N0 | Adaptive OFDM loading | Joint alpha/M loading | Joint gain in nominal loading | Joint SER on transmitted symbols | Joint outage |
|---:|---:|---:|---:|---:|---:|
| 10 dB | 0.940 | 1.091 | 16.1% | 0.794% | 58.69% |
| 15 dB | 1.867 | 2.166 | 16.0% | 0.742% | 35.52% |
| 20 dB | 2.691 | 3.177 | 18.0% | 0.562% | 20.51% |
| 25 dB | 3.243 | 3.956 | 22.0% | 0.461% | 11.58% |
| 30 dB | 3.572 | 4.536 | 27.0% | 0.335% | 6.43% |

Loading uses the nominal data-phase bits/s/Hz convention above. These values refer to the recorded GNU Octave run and its random generator. Different random generators or smaller calibration/test sizes can change numerical values.

Adaptive OFDM has lower SER in this setup. The joint policy spends some of the shared reliability budget to obtain higher nominal loading, while remaining below the 5% design target in the held-out experiment. This supports the adaptive compression/modulation mechanism, not a claim of simultaneous superiority in every metric or a gain from deep learning.

## Verification

- 512 detector cases: 16 channels, four SNR values, and eight modes, comparing all eight soft symbol outputs per case. The maximum absolute MATLAB/Octave-versus-independent-Python difference was $4.68\times10^{-14}$, with zero symbol-decision disagreements.
- An additional 18,000 independently generated fading blocks per average SNR checked nominal loading and SER with a sample-domain implementation. The largest loading and SER differences were 3.29 and 2.88 combined standard errors across the tested comparisons.
- For exact selection CSI, $|h|^2$ follows chi-square(1). Integrating the threshold policy against its known survival probability gives an analytic mean-loading reference. The recorded simulation differed by at most 1.83 standard errors.
- The OFDM Gram matrix agreed with the identity to floating-point precision. The main fading realization had mean channel power 1.00134, versus population value one.

Confidence intervals describe finite channel sampling conditional on the fixed calibration/controller. They do not include all uncertainty from recalibration, changed fading laws, channel ageing, feedback delay, or a different receiver.

## How the demonstration relates to the paper

The paper links channel information to the choice of compression and modulation. This demo follows that causal mechanism: compressed tones create stronger correlation; denser constellations require more reliable separation; the controller changes both variables according to observed channel quality. Its new LS estimator, scalar feedback rule, finite mode set, Monte Carlo thresholds, effective-link model, and nominal bandwidth convention make the experiment small and reviewable. The results demonstrate that mechanism without assigning the paper's original architecture or numerical gains to this implementation.
