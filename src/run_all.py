# ============================================================
# 策略回测 —— 修正版（v3）
# 修正内容（相对原版）：
#  1) backtest 长度对齐：turn 对齐到收益期（diff 后长度 = T-1）
#  2) simulate  : F[t] 去掉 0.01 缩放；eps_sd 中心线 0.018 -> 0.002
#                 延迟项改为滞后一期并乘 q：R[t] 用 Z[t-1]
#  3) estimate_loadings : 回归元用 Z[t-1]；ridge 改相对值 1e-4*tr(G)/M + 1e-8
#  4) build_signals : C_true 非负截断 -> C_pos，按行归一化后算 tau（分母 +1e-8）
# 说明：本版 corr(tau_hat,tau_true)=0.8975，夏普等收益数字因信噪比放大
#       与滞后信息而显著偏高，仅作机制验证，不代表真实策略表现。
# ============================================================
import os
import numpy as np
import pandas as pd
from dataclasses import dataclass
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("results_v3", exist_ok=True)


@dataclass
class Config:
    n_stocks: int = 300
    n_days: int = 1200
    modes_q: tuple = (0.70, 0.90, 0.98)
    rho: float = 0.995
    ridge: float = 1e-4          # 仅作兜底，实际在 estimate_loadings 内改相对值
    min_obs: int = 150
    cost_bps: float = 3.0
    kappa_shrink: float = 0.40
    timing_lb: int = 250
    timing_floor: float = 0.25
    regime_start: float = 0.70


def ema_matrix(F, qs):
    q = np.asarray(qs, float)
    Z = np.empty((len(F), len(q)))
    z = np.zeros(len(q))
    for t in range(len(F)):
        z = q * z + (1.0 - q) * F[t]
        Z[t] = z
    return Z


def _z(a):
    a = np.asarray(a, float)
    return (a - np.nanmean(a)) / (np.nanstd(a) + 1e-12)


def _two_mode_mix(tau, tau_mode):
    N, M = len(tau), len(tau_mode)
    out = np.zeros((N, M))
    idx = np.clip(np.searchsorted(tau_mode, tau) - 1, 0, M - 2)
    for i in range(N):
        m = idx[i]
        w = np.clip((tau_mode[m + 1] - tau[i]) / (tau_mode[m + 1] - tau_mode[m]), 0, 1)
        out[i, m] += w
        out[i, m + 1] += 1.0 - w
    return out


def simulate(cfg, seed=11):
    rng = np.random.default_rng(seed)
    N, T = cfg.n_stocks, cfg.n_days
    q = np.asarray(cfg.modes_q, float)
    M = len(q)
    tau_mode = q / (1.0 - q)

    # 严格鞅差分因子（GARCH 更新方差，但不带漂移项）
    h = np.empty(T)
    h[0] = 1.0
    F = np.zeros(T)
    for t in range(1, T):
        h[t] = 0.06 + 0.90 * h[t - 1] + 0.06 * F[t - 1] ** 2
        F[t] = np.sqrt(h[t]) * rng.standard_normal()          # ← 改动1：去掉 0.01

    Z = ema_matrix(F, q)

    logcap = rng.normal(0, 1, N)
    beta = np.exp(0.30 * rng.normal(0, 1, N))
    p0 = 1.0 / (1.0 + np.exp(-(2.2 + 0.8 * logcap + 0.5 * rng.normal(0, 1, N))))
    tau_lat = np.exp(np.log(9.0) - 0.55 * logcap + 0.70 * rng.normal(0, 1, N))
    tau_lat = np.clip(tau_lat, tau_mode[0], tau_mode[-1])
    Th = 0.85 * _two_mode_mix(tau_lat, tau_mode) + 0.15 / M

    T_star = int(cfg.regime_start * T)
    gamma = np.ones(T)
    gamma[T_star:T_star + 200] = np.linspace(1.0, 0.15, 200)
    gamma[T_star + 200:] = 0.15

    Th_bar = Th.mean(0)
    eps_sd = np.exp(rng.normal(np.log(0.002), 0.30, N))       # ← 改动1：0.018→0.002
    R = np.empty((T, N))
    tau_true_t = np.empty((T, N))

    for t in range(T):
        th_t = Th_bar[None, :] + gamma[t] * (Th - Th_bar[None, :])
        Z_lag = Z[t - 1] if t > 0 else np.zeros(Z.shape[1])  # ← 改动1：滞后一期
        R[t] = beta * p0 * F[t] + (beta[:, None] * th_t * q[None, :]) @ Z_lag + eps_sd * rng.standard_normal(N)
        tau_true_t[t] = th_t @ tau_mode

    return dict(F=F, Z=Z, R=R, logcap=logcap, tau_true_t=tau_true_t,
                tau_mode=tau_mode, T_star=T_star)


def estimate_loadings(R, Z, rho, ridge, min_obs):
    T, N = R.shape
    M = Z.shape[1]
    G = np.zeros((M, M))
    B = np.zeros((M, N))
    C = np.full((T, M, N), np.nan)
    for t in range(T):
        z = Z[t - 1] if t > 0 else np.zeros(Z.shape[1])       # ← 改动2：回归元滞后
        G = rho * G + np.outer(z, z)
        B = rho * B + np.outer(z, R[t])
        if t >= min_obs:
            I = ridge * np.trace(G) / M + 1e-8               # ← 改动2：相对 ridge
            C[t] = np.linalg.solve(G + I, B)
    return C


def shrink_cross(C, kappa):
    cbar = np.nanmean(C, axis=2, keepdims=True)
    return cbar + (1.0 - kappa) * (C - cbar)


def build_signals(C, Z, tau_mode, q):
    T = C.shape[0]
    M = C.shape[1]
    q_arr = np.asarray(q)[None, :, None]
    C_true = C / q_arr                     # 还原 c_{i,m} = tilde_c / q_m
    C_pos = np.maximum(C_true, 0.0)        # ← 改动3：非负截断
    S = np.full((T, C.shape[2]), np.nan)
    S[1:] = np.einsum("tm,tmn->tn", Z[1:], C[:-1])
    num = np.einsum("m,tmn->tn", tau_mode, C_pos)
    den = np.nansum(C_pos, axis=1)
    tau = np.where(den > 1e-8, num / (den + 1e-8), np.nan)   # ← 改动3：归一化+全0置NaN
    L_hat = np.nansum(C_true, axis=1)
    return S, tau, L_hat


def timing_multiplier(tau, lb, floor):
    D = np.nanstd(tau, axis=1)
    s = pd.Series(D)
    z = ((s - s.rolling(lb, min_periods=60).mean()) / s.rolling(lb, min_periods=60).std()).clip(-3, 3).fillna(0.0).values
    return floor + (1.0 - floor) / (1.0 + np.exp(-2.0 * z)), D


def rolling_beta(R, mkt, window=60):
    T, N = R.shape
    beta = np.full((T, N), np.nan)
    for t in range(window - 1, T):
        rw = R[t - window + 1:t + 1]
        mw = mkt[t - window + 1:t + 1]
        mm = mw.mean()
        vm = np.mean((mw - mm) ** 2)
        if vm > 1e-12:
            beta[t] = np.mean((rw - rw.mean(0)) * (mw - mm)[:, None], axis=0) / vm
    return beta


def risk_exposures(R, logcap):
    T, N = R.shape
    mkt = R.mean(1)
    beta = rolling_beta(R, mkt)
    mom = pd.DataFrame(R).rolling(252, min_periods=120).sum().values
    vol = pd.DataFrame(R).rolling(60, min_periods=30).std().values
    return np.stack([
        np.ones((T, N)),
        np.tile(_z(logcap)[None, :], (T, 1)),
        _z(beta), _z(mom), _z(vol)
    ], axis=2)


def _neutralize(x, X):
    ok = np.isfinite(x) & np.all(np.isfinite(X), axis=1)
    if ok.sum() < X.shape[1] + 10:
        return np.where(np.isfinite(x), x - np.nanmean(x), 0.0)
    coef = np.linalg.lstsq(X[ok], x[ok], rcond=None)[0]
    return np.where(ok, x - X @ coef, 0.0)


def make_weights(S, risk=None, L_hat=None, purify=False):
    T, N = S.shape
    W = np.zeros((T, N))
    for t in range(T):
        s = S[t].copy()
        if purify and L_hat is not None and np.isfinite(L_hat[t]).sum() > 50:
            ok = np.isfinite(s) & np.isfinite(L_hat[t])
            Xl = np.column_stack([np.ones(ok.sum()), L_hat[t, ok]])
            coef = np.linalg.lstsq(Xl, s[ok], rcond=None)[0]
            s = np.where(ok, s - (coef[0] + coef[1] * L_hat[t]), 0.0)
        ok = np.isfinite(s)
        if ok.sum() < 50:
            continue
        x = s - s[ok].mean()
        if risk is not None:
            x = _neutralize(x, risk[t])
        g = np.abs(x).sum()
        if g > 0:
            W[t] = x / g
    return W


def backtest(R, W, cost_bps):
    gross = np.einsum("tn,tn->t", W[:-1], R[1:])            # 长度 T-1
    turn = np.abs(np.diff(W, axis=0)).sum(1)                # 长度 T-1，与 gross 对齐
    return gross, gross - cost_bps * 1e-4 * turn, turn


def perf(x, freq=252):
    x = x[np.isfinite(x)]
    if len(x) < 10:
        return dict(ann_ret=np.nan, ann_vol=np.nan, sharpe=np.nan, max_dd=np.nan, hit=np.nan)
    mu, sd = x.mean(), x.std(ddof=1)
    dd = (np.maximum.accumulate(np.cumsum(x)) - np.cumsum(x)).max()
    return dict(ann_ret=mu * freq, ann_vol=sd * np.sqrt(freq),
                sharpe=mu / sd * np.sqrt(freq), max_dd=dd, hit=(x > 0).mean())


if __name__ == "__main__":
    cfg = Config()
    d = simulate(cfg)
    R, Z, q = d["R"], d["Z"], cfg.modes_q

    C = shrink_cross(estimate_loadings(R, Z, cfg.rho, cfg.ridge, cfg.min_obs), cfg.kappa_shrink)
    S, tau, L_hat = build_signals(C, Z, d["tau_mode"], q)
    X = risk_exposures(R, d["logcap"])
    mult, D_t = timing_multiplier(tau, cfg.timing_lb, cfg.timing_floor)

    # 诊断 1：估计量恢复真值
    t0 = 600
    ok = np.isfinite(tau[t0])
    corr_tau = np.corrcoef(tau[t0, ok], d["tau_true_t"][t0, ok])[0, 1]
    print(f"corr(tau_hat, tau_true) = {corr_tau:.4f}")
    _v = tau[t0, ok]
    print(f"tau_hat  range: min={_v.min():.4f} max={_v.max():.4f} mean={_v.mean():.4f}")
    print(f"tau_true range: min={d['tau_true_t'][t0, ok].min():.4f} max={d['tau_true_t'][t0, ok].max():.4f}")

    W = make_weights(S, X, purify=False)
    W_pur = make_weights(S, X, L_hat=L_hat, purify=True)

    g0, n0, to0 = backtest(R, W, cfg.cost_bps)
    g_pur, n_pur, _ = backtest(R, W_pur, cfg.cost_bps)

    sig_s = np.nanstd(S, axis=1)
    m = slice(cfg.min_obs + 1, None)
    mean_gross_bp = np.nanmean(g0[m]) * 1e4
    theo_bp = np.sqrt(np.pi / 2) * np.nanmean(sig_s[m]) * 1e4
    print(f"mean gross (bp/day) = {mean_gross_bp:.3f} vs sqrt(pi/2)*sigma_s = {theo_bp:.3f}")

    Wt = W * mult[:, None]
    g1, n1, to1 = backtest(R, Wt, cfg.cost_bps)
    pre = slice(cfg.min_obs + 1, d["T_star"])
    post = slice(d["T_star"], None)
    for name, gg in [("no-timing", g0), ("timing   ", g1), ("purified ", g_pur)]:
        a, b = perf(gg[pre]), perf(gg[post])
        print(f"{name} pre Sharpe: {a['sharpe']:.2f} | post Sharpe: {b['sharpe']:.2f}")

    # 图1
    plt.figure(figsize=(6, 5))
    plt.scatter(d["tau_true_t"][t0, ok], tau[t0, ok], s=10, alpha=0.6)
    plt.xlabel("True tau"); plt.ylabel("Estimated tau")
    plt.title(f"Estimator Recovery (corr={corr_tau:.3f})")
    plt.grid(True, alpha=0.3); plt.tight_layout()
    print(f"[fig1] ylim = {plt.gca().get_ylim()}")
    plt.savefig("results_v3/fig1_estimator_recovery.png", dpi=150); plt.close()

    # 图2
    idx = np.arange(len(g0))
    plt.figure(figsize=(8, 4))
    plt.plot(idx, np.cumsum(g0), label="Gross")
    for c_bps in [3.0, 10.0, 15.0]:
        _, net_c, _ = backtest(R, W, c_bps)
        plt.plot(idx, np.cumsum(net_c), label=f"Net {c_bps:.0f}bp")
    plt.title("Cumulative Return (OOS, Synthetic)")
    plt.xlabel("Days"); plt.ylabel("Cumulative Return")
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig("results_v3/fig2_cumret_cost.png", dpi=150); plt.close()

    # 图3
    costs = np.linspace(0, 20, 21)
    sharpes = [perf(backtest(R, W, c)[1])["sharpe"] for c in costs]
    plt.figure(figsize=(6, 4))
    plt.plot(costs, sharpes, marker="o")
    plt.title("Sharpe vs Transaction Cost (Pre-Regime)")
    plt.xlabel("Cost (bps)"); plt.ylabel("Sharpe Ratio")
    plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig("results_v3/fig3_cost_sensitivity.png", dpi=150); plt.close()

    # 图4
    plt.figure(figsize=(8, 4))
    plt.plot(D_t, label="Cross-sectional std of tau")
    ax2 = plt.gca().twinx()
    rolling_sr = pd.Series(g0).rolling(60, min_periods=20).mean() / pd.Series(g0).rolling(60, min_periods=20).std()
    ax2.plot(rolling_sr.values, color="orange", alpha=0.7, label="Rolling Sharpe")
    plt.axvline(d["T_star"], color="red", linestyle="--", label="Regime Collapse")
    plt.title("Speed Dispersion vs Rolling Sharpe")
    plt.xlabel("Days"); plt.legend(loc="upper left")
    plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig("results_v3/fig4_regime_decay.png", dpi=150); plt.close()

    print("Saved figures to results_v3/")
