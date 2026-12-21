# delay-spectrum-arb
Cross-sectional price-delay spectrum arbitrage research (EWLS + shrinkage + OOS/cost/failure diagnostics)
# Delay-Spectrum Arbitrage (DSA)

Cross-sectional price-delay spectrum arbitrage research framework: estimating heterogeneous information-diffusion speeds across assets via shared-regressor EWLS, James–Stein shrinkage, and strict out-of-sample / transaction-cost / failure diagnostics.

## 1. Research Hypothesis

Under short-sale constraints, limited attention, and slow institutional rebalancing, assets absorb a common factor shock at different speeds (Lo & MacKinlay 1990; Hou & Moskowitz 2005). We parameterize the cross-sectional distribution-lag kernel as a convex combination of $M$ exponential-decay (EMA) modes.

## 2. Model

- Factor EMA basis: $\(Z_{m,t} = \sum_{j\ge0}(1-q_m)q_m^j F_{t-j}\)$
- Predictive signal:  $$\(s_{i,t} = \mathbb{E}{r_{i,t+1}\mid\mathcal{F}_t} = \sum_{m=1}^M \tilde c_{i,m} Z_{m,t}\), where \(\tilde c_{i,m} = q_m c_{i,m}\), \(c_{i,m}=\beta_i\Theta_{i,m}\).$$
- Average delay: $\(\tau_i = \frac{\sum_m c_{i,m}\bar\tau_m}{\sum_m c_{i,m}}\)$
- Dollar-neutral portfolio: $\(w_{i,t} = \frac{\tilde s_{i,t}}{\sum_j |\tilde s_{j,t}|}\)$
- Theoretical P&L identity under cross-sectional symmetry:  $$\(\mathbb{E}{\pi_{t+1}\mid\mathcal{F}_t} \approx \sqrt{\frac{\pi}{2}}\,\sigma_{s,t} \approx 1.2533\,\sigma_{s,t}\).$$

## 3. Estimation Pipeline

1. Shared-regressor batched EWLS:
   $G_t = \rho G_{t-1} + z_t z_t^\top$, $B_t = \rho B_{t-1} + z_t r_t^\top$, $\hat C_t = (G_t+\lambda I)^{-1}B_t$.
2. Cross-sectional shrinkage toward the mean to retain relative speed ranking.
3. Strict OOS signal construction using lagged coefficients.
4. Risk neutralization against `[1, log_cap, beta_60d, mom_252d, vol_60d]`.
5. Diagnostics: estimator recovery, P&L identity check, cost sensitivity (0–20 bps), loadings purification, regime-collapse decay.

## 4. Repository Structure

```text
delay-spectrum-arb/
├── README.md
├── LICENSE
├── .gitignore
├── src/
│   └── run_all.py
└── results/
    ├── fig1_estimator_recovery.png
    ├── fig2_cumret_cost.png
    ├── fig3_cost_sensitivity.png
    └── fig4_regime_decay.png
```

## 5. Reproduce

```bash
pip install -r requirements.txt
python src/run_all.py
```

## 6. Disclaimer

This repository is a research blueprint and diagnostic framework. Synthetic simulation validates estimator identifiability, signal construction, and P&L identities; empirical viability on real data after transaction costs must be verified separately.
