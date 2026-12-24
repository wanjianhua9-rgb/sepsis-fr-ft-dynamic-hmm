#!/usr/bin/env python3
"""
Direction 2 (Vectorized Fast Edition):
Multivariate Missing-Aware Gaussian HMM & State-Stratified Counterfactual Fluid Analysis
(MIMIC-IV 3.1 Derivation + eICU-CRD 2.0 External Zero-Shot Validation)
"""

import os
import json
import time
import math
import numpy as np
import pandas as pd
from scipy.special import logsumexp, expit
from scipy.optimize import minimize
from scipy import stats

from _paths import DERIVED_DIR, RESULTS_DIR

OUT_DIR = str(RESULTS_DIR)          # aggregate tables + verified bundle
IN_DIR = str(DERIVED_DIR)           # patient-level longitudinal / decoded epochs
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(IN_DIR, exist_ok=True)

EMISSION_COLS = ["log_lactate", "map", "log_uop", "pf_ratio", "cvp", "cum_fluid_bal_l"]
T_MAX = 12


def _fit_l2_logit(X, y, lam=2.0):
    n, p = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    def loss_and_grad(w):
        z = np.clip(Xb @ w, -30, 30)
        pr = expit(z)
        ll = -np.mean(y * np.log(np.clip(pr, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - pr, 1e-12, 1.0)))
        reg = 0.5 * (lam / n) * np.sum(w[1:] ** 2)
        g = (Xb.T @ (pr - y)) / n
        g[1:] += (lam / n) * w[1:]
        return float(ll + reg), g
    res = minimize(loss_and_grad, np.zeros(p + 1), jac=True, method="L-BFGS-B", options={"maxiter": 200})
    return res.x


def _pred_logit(w, X):
    return expit(np.clip(np.hstack([np.ones((X.shape[0], 1)), X]) @ w, -30, 30))


def _fit_ridge(X, y, alpha=5.0):
    n, p = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    reg = np.eye(p + 1) * alpha
    reg[0, 0] = 0.0
    return np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)


def _pred_ridge(w, X):
    return np.hstack([np.ones((X.shape[0], 1)), X]) @ w


def _group_kfold_splits(groups, n_splits=5):
    uniq = np.unique(groups)
    rng = np.random.RandomState(42)
    uniq = uniq[rng.permutation(len(uniq))]
    folds = {g: i % n_splits for i, g in enumerate(uniq)}
    g_fold = np.array([folds[g] for g in groups])
    for k in range(n_splits):
        va = np.where(g_fold == k)[0]
        tr = np.where(g_fold != k)[0]
        if len(va) > 0 and len(tr) > 0:
            yield tr, va


def prepare_df(path, ref_stats=None, rel_cum_bal=True):
    df = pd.read_csv(path).sort_values(["stay_id", "epoch"]).reset_index(drop=True)
    df["log_lactate"] = np.log1p(df["lactate"].clip(lower=0, upper=35))
    df["log_uop"] = np.log1p(df["uop_ml_kg_h"].clip(lower=0, upper=15))
    df["cum_fluid_bal_l"] = (df["cum_fluid_bal_ml"] / 1000.0).clip(lower=-10.0, upper=30.0)
    df["prev_bal_6h_l"] = df.groupby("stay_id")["bal_6h_ml"].shift(1).fillna(0.0) / 1000.0
    df["prev_in_6h_l"] = df.groupby("stay_id")["in_fluid_6h_ml"].shift(1).fillna(0.0) / 1000.0
    df["pf_next"] = df.groupby("stay_id")["pf_ratio"].shift(-1)
    df["delta_pf_next"] = df["pf_next"] - df["pf_ratio"]

    if ref_stats is None:
        stats_d = {c: (float(df[c].dropna().mean()), float(df[c].dropna().std(ddof=0)) + 1e-6) for c in EMISSION_COLS}
    else:
        stats_d = dict(ref_stats)
        if rel_cum_bal:
            s = df["cum_fluid_bal_l"].dropna()
            stats_d["cum_fluid_bal_l"] = (float(s.mean()), float(s.std(ddof=0)) + 1e-6)

    z_cols = []
    for c in EMISSION_COLS:
        mu, sd = stats_d[c]
        zc = f"z_{c}"
        df[zc] = (df[c] - mu) / sd
        z_cols.append(zc)
    return df, stats_d, z_cols


def build_tensor(df, z_cols):
    """Build padded (N, T_MAX, D) tensor, obs mask (N, T_MAX, D), valid epoch mask (N, T_MAX)."""
    stays = df["stay_id"].unique()
    s2i = {s: i for i, s in enumerate(stays)}
    N, D = len(stays), len(z_cols)
    X = np.full((N, T_MAX, D), np.nan, dtype=np.float64)
    valid = np.zeros((N, T_MAX), dtype=bool)
    row_i = df["stay_id"].map(s2i).to_numpy()
    row_t = df["epoch"].to_numpy()
    X[row_i, row_t, :] = df[z_cols].to_numpy(dtype=np.float64)
    valid[row_i, row_t] = True
    obs_mask = ~np.isnan(X)
    X0 = np.where(obs_mask, X, 0.0)
    return X0, obs_mask, valid, row_i, row_t


class FastMaskedGaussianHMM:
    """Fully vectorized (N, T, K) missing-aware diagonal Gaussian HMM."""

    def __init__(self, n_states=4, n_features=6, max_iter=50, tol=1e-4, min_var=0.20, random_state=42):
        self.K = n_states
        self.D = n_features
        self.max_iter = max_iter
        self.tol = tol
        self.min_var = min_var
        self.rng = np.random.RandomState(random_state)

    def _init_params(self, X0, obs_mask):
        w = obs_mask.sum(axis=(0, 1))
        obs_m = X0.sum(axis=(0, 1)) / np.clip(w, 1, None)
        obs_v = ((X0 - obs_m[None, None, :]) ** 2 * obs_mask).sum(axis=(0, 1)) / np.clip(w, 1, None)
        obs_sd = np.sqrt(np.clip(obs_v, 0.1, None))
        self.means = obs_m[None, :] + self.rng.normal(0, 0.9, size=(self.K, self.D)) * obs_sd[None, :]
        self.vars = np.ones((self.K, self.D), dtype=np.float64)
        self.pi = np.ones(self.K, dtype=np.float64) / self.K
        A = np.full((self.K, self.K), 0.25 / max(1, self.K - 1), dtype=np.float64)
        np.fill_diagonal(A, 0.75)
        self.A = A

    def _log_emit_all(self, X0, obs_mask):
        # X0: (N, T, D), means: (K, D) -> logB: (N, T, K)
        N, T, D = X0.shape
        logB = np.zeros((N, T, self.K), dtype=np.float64)
        log_2pi = math.log(2.0 * math.pi)
        for k in range(self.K):
            diff2 = (X0 - self.means[k][None, None, :]) ** 2
            ll = -0.5 * (log_2pi + np.log(self.vars[k])[None, None, :] + diff2 / self.vars[k][None, None, :])
            logB[:, :, k] = np.sum(ll * obs_mask, axis=2)
        return logB

    def _fb_all(self, logB, valid):
        N, T, K = logB.shape
        log_pi = np.log(np.clip(self.pi, 1e-12, 1.0))
        log_A = np.log(np.clip(self.A, 1e-12, 1.0))
        # Ensure padded epochs contribute 0 log-emission (and don't advance)
        logB_v = np.where(valid[:, :, None], logB, 0.0)

        log_alpha = np.zeros((N, T, K), dtype=np.float64)
        log_alpha[:, 0, :] = log_pi[None, :] + logB_v[:, 0, :]
        for t in range(1, T):
            step = logB_v[:, t, :] + logsumexp(log_alpha[:, t - 1, :, None] + log_A[None, :, :], axis=1)
            log_alpha[:, t, :] = np.where(valid[:, t, None], step, log_alpha[:, t - 1, :])

        ll_vec = logsumexp(log_alpha[:, -1, :], axis=1)
        total_ll = float(np.sum(ll_vec))

        log_beta = np.zeros((N, T, K), dtype=np.float64)
        for t in range(T - 2, -1, -1):
            next_v = valid[:, t + 1, None]
            step = logsumexp(log_A[None, :, :] + (logB_v[:, t + 1, :] + log_beta[:, t + 1, :])[:, None, :], axis=2)
            log_beta[:, t, :] = np.where(next_v, step, 0.0)

        log_gamma = log_alpha + log_beta - ll_vec[:, None, None]
        gamma = np.exp(log_gamma)
        gamma /= np.clip(gamma.sum(axis=2, keepdims=True), 1e-12, None)
        gamma = gamma * valid[:, :, None]

        # Expected transitions summed over all valid (t -> t+1) pairs
        xi_sum = np.zeros((K, K), dtype=np.float64)
        for t in range(T - 1):
            pair_v = (valid[:, t] & valid[:, t + 1])
            if not np.any(pair_v):
                continue
            log_xi = (
                log_alpha[pair_v, t, :, None]
                + log_A[None, :, :]
                + logB_v[pair_v, t + 1, None, :]
                + log_beta[pair_v, t + 1, None, :]
                - ll_vec[pair_v, None, None]
            )
            xi_sum += np.sum(np.exp(log_xi), axis=0)
        return total_ll, gamma, xi_sum

    def fit(self, X0, obs_mask, valid):
        self._init_params(X0, obs_mask)
        prev_ll = -np.inf
        mask_f = obs_mask.astype(np.float64)
        for _ in range(self.max_iter):
            logB = self._log_emit_all(X0, obs_mask)
            total_ll, gamma, xi_sum = self._fb_all(logB, valid)

            # M-step
            pi_new = np.clip(gamma[:, 0, :].sum(axis=0), 1e-6, None)
            self.pi = pi_new / pi_new.sum()

            A_new = xi_sum + 1e-3
            self.A = A_new / A_new.sum(axis=1, keepdims=True)

            # Weighted means/vars across (N, T)
            # gamma: (N, T, K), mask_f: (N, T, D)
            g_flat = gamma.reshape(-1, self.K)
            m_flat = mask_f.reshape(-1, self.D)
            x_flat = X0.reshape(-1, self.D)
            w_acc = g_flat.T @ m_flat
            x_acc = g_flat.T @ x_flat
            x2_acc = g_flat.T @ (x_flat ** 2)
            denom = np.clip(w_acc, 1e-6, None)
            self.means = x_acc / denom
            self.vars = np.clip((x2_acc / denom) - (self.means ** 2), self.min_var, 20.0)

            if abs(total_ll - prev_ll) / (abs(prev_ll) + 1e-6) < self.tol:
                break
            prev_ll = total_ll

        self.loglik_ = total_ll
        n_params = (self.K - 1) + self.K * (self.K - 1) + 2 * self.K * self.D
        n_obs = int(obs_mask.sum())
        self.aic_ = 2 * n_params - 2 * total_ll
        self.bic_ = math.log(max(n_obs, 1)) * n_params - 2 * total_ll
        self.n_params_ = n_params
        self.n_obs_ = n_obs
        return self

    def decode(self, X0, obs_mask, valid):
        logB = self._log_emit_all(X0, obs_mask)
        total_ll, gamma, _ = self._fb_all(logB, valid)
        return gamma, total_ll

    def permute_states(self, order):
        order = np.array(order, dtype=int)
        self.pi = self.pi[order]
        self.A = self.A[np.ix_(order, order)]
        self.means = self.means[order]
        self.vars = self.vars[order]


def assign_fr_ft_labels(means):
    perf_def = means[:, 0] - means[:, 1] - means[:, 2]
    cong_bur = -means[:, 3] + means[:, 4] + means[:, 5]
    idx_perf_hi = np.argsort(-perf_def)[:2]
    idx_perf_lo = np.argsort(perf_def)[:2]
    hi_order = sorted(idx_perf_hi, key=lambda k: cong_bur[k])
    lo_order = sorted(idx_perf_lo, key=lambda k: cong_bur[k])
    order = [int(hi_order[0]), int(hi_order[1]), int(lo_order[0]), int(lo_order[1])]
    return order, perf_def[order].tolist(), cong_bur[order].tolist()


def compute_evalue(rr):
    if rr <= 0 or math.isnan(rr):
        return np.nan
    r = rr if rr >= 1.0 else (1.0 / rr)
    return float(r + math.sqrt(r * (r - 1.0)))


def crossfit_aipw_state(sub_df, treatment_col, outcome_col, is_binary=True, n_splits=5):
    d = sub_df.dropna(subset=[outcome_col, treatment_col]).copy().reset_index(drop=True)
    if len(d) < 200 or d[treatment_col].nunique() < 2:
        return None
    base_covs = [
        "epoch", "age", "sex_male", "weight_kg", "chf", "ckd", "copd", "cirrhosis",
        "diabetes", "inf_pulm", "inf_abd", "inf_uti", "vaso_active", "map", "log_uop",
        "log_lactate", "pf_ratio", "cvp", "cum_fluid_bal_l", "prev_bal_6h_l"
    ]
    base_covs = [c for c in base_covs if c in d.columns]
    X_parts = []
    for c in base_covs:
        col = d[c].copy()
        if col.isna().any():
            X_parts.append(col.isna().astype(np.float64).rename(f"{c}_miss"))
            col = col.fillna(col.median() if col.notna().any() else 0.0)
        X_parts.append(col.astype(np.float64))
    X = pd.concat(X_parts, axis=1).to_numpy(dtype=np.float64)
    A = d[treatment_col].to_numpy(dtype=np.float64)
    Y = d[outcome_col].to_numpy(dtype=np.float64)
    groups = d["stay_id"].to_numpy()
    n_unique = len(np.unique(groups))
    k_splits = min(n_splits, max(2, n_unique // 10))

    e_hat = np.zeros(len(d), dtype=np.float64)
    mu1 = np.zeros(len(d), dtype=np.float64)
    mu0 = np.zeros(len(d), dtype=np.float64)

    for tr_idx, va_idx in _group_kfold_splits(groups, n_splits=k_splits):
        mu_x = X[tr_idx].mean(axis=0)
        sd_x = np.where(X[tr_idx].std(axis=0) < 1e-6, 1.0, X[tr_idx].std(axis=0))
        Xtr = (X[tr_idx] - mu_x) / sd_x
        Xva = (X[va_idx] - mu_x) / sd_x
        w_ps = _fit_l2_logit(Xtr, A[tr_idx], lam=2.0)
        e_hat[va_idx] = np.clip(_pred_logit(w_ps, Xva), 0.05, 0.95)
        tr1 = tr_idx[A[tr_idx] == 1]
        tr0 = tr_idx[A[tr_idx] == 0]
        Xtr1 = (X[tr1] - mu_x) / sd_x
        Xtr0 = (X[tr0] - mu_x) / sd_x
        if is_binary:
            mu1[va_idx] = _pred_logit(_fit_l2_logit(Xtr1, Y[tr1], lam=2.0), Xva) if len(np.unique(Y[tr1])) >= 2 else float(np.mean(Y[tr1]))
            mu0[va_idx] = _pred_logit(_fit_l2_logit(Xtr0, Y[tr0], lam=2.0), Xva) if len(np.unique(Y[tr0])) >= 2 else float(np.mean(Y[tr0]))
        else:
            mu1[va_idx] = _pred_ridge(_fit_ridge(Xtr1, Y[tr1], alpha=5.0), Xva)
            mu0[va_idx] = _pred_ridge(_fit_ridge(Xtr0, Y[tr0], alpha=5.0), Xva)

    psi1 = mu1 + (A * (Y - mu1)) / e_hat
    psi0 = mu0 + ((1.0 - A) * (Y - mu0)) / (1.0 - e_hat)
    tau = psi1 - psi0
    ate = float(np.mean(tau))
    r1 = float(np.mean(psi1))
    r0 = float(np.mean(psi0))

    tmp = pd.DataFrame({"stay_id": groups, "tau": tau})
    pt_sums = tmp.groupby("stay_id")["tau"].apply(lambda s: (s - ate).sum()).to_numpy()
    se = float(math.sqrt(np.sum(pt_sums ** 2)) / len(d))
    ci_lo, ci_hi = ate - 1.96 * se, ate + 1.96 * se
    z = ate / se if se > 0 else 0.0
    pval = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))

    w_ow = np.where(A == 1, 1.0 - e_hat, e_hat)
    smd_pre, smd_post = [], []
    cov_names = []
    # Match columns corresponding to base_covs (skip _miss indicators)
    col_idx = 0
    for c in base_covs:
        if d[c].isna().any():
            col_idx += 1
        col = X[:, col_idx]
        col_idx += 1
        sd_p = math.sqrt((col[A == 1].var() + col[A == 0].var()) / 2.0)
        if sd_p > 1e-6:
            smd_pre.append(abs(col[A == 1].mean() - col[A == 0].mean()) / sd_p)
            m1w = np.average(col[A == 1], weights=w_ow[A == 1])
            m0w = np.average(col[A == 0], weights=w_ow[A == 0])
            smd_post.append(abs(m1w - m0w) / sd_p)
            cov_names.append(c)

    e_val, e_val_ci = np.nan, np.nan
    if is_binary and r0 > 0.01 and r1 > 0.01:
        e_val = compute_evalue(r1 / r0)
        if ci_lo <= 0 <= ci_hi:
            e_val_ci = 1.0
        else:
            r_bound = ((r0 + ci_lo) / r0) if ate > 0 else ((r0 + ci_hi) / r0)
            e_val_ci = compute_evalue(max(0.05, r_bound))

    return {
        "n_epochs": int(len(d)), "n_patients": int(n_unique),
        "n_treated": int(A.sum()), "n_control": int((1 - A).sum()),
        "risk_treated": round(r1, 4), "risk_control": round(r0, 4),
        "ate": round(ate, 4), "se": round(se, 4),
        "ci_lo": round(ci_lo, 4), "ci_hi": round(ci_hi, 4),
        "p_value": pval,
        "e_value": round(e_val, 2) if not math.isnan(e_val) else None,
        "e_value_ci": round(e_val_ci, 2) if not math.isnan(e_val_ci) else None,
        "max_smd_pre": round(float(max(smd_pre)), 3) if smd_pre else None,
        "max_smd_post": round(float(max(smd_post)), 3) if smd_post else None,
        "_smd_detail": list(zip(cov_names, [round(x, 3) for x in smd_pre], [round(x, 3) for x in smd_post])),
    }


def main():
    t0 = time.time()
    print("=== Direction 2 (Vectorized): Masked Gaussian HMM & Causal Analysis ===", flush=True)
    with open(os.path.join(OUT_DIR, "d2_strobe_counts.json")) as f:
        strobe = json.load(f)

    m_df, m_stats, z_cols = prepare_df(os.path.join(IN_DIR, "mimic_d2_longitudinal_72h.csv"), ref_stats=None, rel_cum_bal=False)
    e_df, e_stats, _ = prepare_df(os.path.join(IN_DIR, "eicu_d2_longitudinal_72h.csv"), ref_stats=m_stats, rel_cum_bal=True)

    mX, mObs, mVal, m_ri, m_rt = build_tensor(m_df, z_cols)
    eX, eObs, eVal, e_ri, e_rt = build_tensor(e_df, z_cols)
    print(f"Tensors built: MIMIC {mX.shape}, eICU {eX.shape} ({time.time()-t0:.1f}s)", flush=True)

    # 1. Model Selection K=2..6 (5 restarts each!)
    bic_rows = []
    best_k4 = None
    for K in [2, 3, 4, 5, 6]:
        best_m = None
        for seed in [42, 101, 202, 303, 2026]:
            hmm = FastMaskedGaussianHMM(n_states=K, n_features=len(z_cols), max_iter=50, tol=1e-4, random_state=seed)
            hmm.fit(mX, mObs, mVal)
            if best_m is None or hmm.loglik_ > best_m.loglik_:
                best_m = hmm
        gammas, _ = best_m.decode(mX, mObs, mVal)
        g_valid = gammas[m_ri, m_rt, :]
        max_p = np.max(g_valid, axis=1)
        ent = -np.sum(g_valid * np.log(np.clip(g_valid, 1e-12, 1.0)), axis=1)
        rel_ent = 1.0 - float(np.mean(ent) / math.log(K))
        min_prev = float(np.min(np.bincount(np.argmax(g_valid, axis=1), minlength=K)) / len(g_valid))
        bic_rows.append({
            "K": K, "n_params": best_m.n_params_, "loglik": round(best_m.loglik_, 1),
            "AIC": round(best_m.aic_, 1), "BIC": round(best_m.bic_, 1),
            "mean_max_posterior": round(float(np.mean(max_p)), 3),
            "relative_entropy": round(rel_ent, 3),
            "min_state_prev_pct": round(min_prev * 100, 1),
        })
        print(f"  K={K}: LogLik={best_m.loglik_:,.1f} | BIC={best_m.bic_:,.1f} | Entropy={rel_ent:.3f} | MinPrev={min_prev*100:.1f}% ({time.time()-t0:.1f}s)", flush=True)
        if K == 4:
            best_k4 = best_m

    pd.DataFrame(bic_rows).to_csv(os.path.join(OUT_DIR, "TableS1_HMM_Model_Selection.csv"), index=False)

    # 2. Label K=4 into Q1..Q4
    order, perf_scores, cong_scores = assign_fr_ft_labels(best_k4.means)
    best_k4.permute_states(order)
    state_names = [
        "Q1: FR+/FT+ (Hypoperfused, Tolerant)",
        "Q2: FR+/FT− (Hypoperfused, Intolerant)",
        "Q3: FR−/FT+ (Stabilized, Tolerant)",
        "Q4: FR−/FT− (Stabilized, Congested)",
    ]
    state_short = ["Q1: FR+/FT+", "Q2: FR+/FT−", "Q3: FR−/FT+", "Q4: FR−/FT−"]
    for k in range(4):
        print(f"  {state_short[k]:12s} | PerfDef={perf_scores[k]:+.2f} | CongBur={cong_scores[k]:+.2f} | means={np.round(best_k4.means[k], 2)}", flush=True)

    def attach(df, X, obs, val, ri, rt, label):
        gammas, ll = best_k4.decode(X, obs, val)
        gv = gammas[ri, rt, :]
        df = df.copy()
        df["state"] = np.argmax(gv, axis=1)
        df["max_post"] = np.max(gv, axis=1)
        for k in range(4):
            df[f"p_state_{k}"] = np.round(gv[:, k], 4)
        df["next_state"] = df.groupby("stay_id")["state"].shift(-1)
        df["next_is_ft_neg"] = df["next_state"].isin([1, 3]).astype(float)
        df.loc[df["next_state"].isna(), "next_is_ft_neg"] = np.nan
        df["A_gt500"] = (df["in_fluid_6h_ml"] > 500.0).astype(int)
        df["A_gt250"] = (df["in_fluid_6h_ml"] > 250.0).astype(int)
        df["A_gt1000"] = (df["in_fluid_6h_ml"] > 1000.0).astype(int)
        n_trans = df.groupby("stay_id")["state"].apply(lambda s: int((s != s.shift(1)).sum() - 1))
        pct_sw = float((n_trans >= 1).mean() * 100)
        print(f"  Decoded {label}: LogLik={ll:,.1f} | MeanMaxPost={df['max_post'].mean():.3f} | Switched>=1x: {pct_sw:.1f}% (med={n_trans.median():.0f})", flush=True)
        return df, pct_sw, float(n_trans.median())

    m_df, m_sw_pct, m_sw_med = attach(m_df, mX, mObs, mVal, m_ri, m_rt, "MIMIC-IV")
    e_df, e_sw_pct, e_sw_med = attach(e_df, eX, eObs, eVal, e_ri, e_rt, "eICU-CRD (zero-shot)")

    m_df.to_csv(os.path.join(IN_DIR, "mimic_epochs_decoded.csv"), index=False)
    e_df.to_csv(os.path.join(IN_DIR, "eicu_epochs_decoded.csv"), index=False)

    # 3. Emission profiles (Table S2)
    prof_rows = []
    for coh_name, df_c in [("MIMIC-IV", m_df), ("eICU-CRD", e_df)]:
        for k in range(4):
            sub = df_c[df_c["state"] == k]
            row = {
                "Cohort": coh_name, "State": state_short[k],
                "N_epochs": int(len(sub)), "Epoch_pct": round(100.0 * len(sub) / len(df_c), 1),
                "Mort28d_pct": round(100.0 * sub["mort_28d"].mean(), 1),
                "Vaso_pct": round(100.0 * sub["vaso_active"].mean(), 1),
                "Lactate_med": round(float(sub["lactate"].median()), 2),
                "MAP_med": round(float(sub["map"].median()), 1),
                "UOP_med": round(float(sub["uop_ml_kg_h"].median()), 2),
                "PF_med": round(float(sub["pf_ratio"].median()), 1),
                "CVP_med": round(float(sub["cvp"].median()), 1),
                "CumBal_L_med": round(float(sub["cum_fluid_bal_ml"].median() / 1000.0), 2),
                "In6h_mL_med": round(float(sub["in_fluid_6h_ml"].median()), 0),
                "In6h_gt500_pct": round(100.0 * sub["A_gt500"].mean(), 1),
            }
            if "aki_7d" in sub.columns:
                row["AKI7d_pct"] = round(100.0 * sub["aki_7d"].mean(), 1)
            if "ntprobnp_72h" in sub.columns:
                sb = sub.drop_duplicates("stay_id")["ntprobnp_72h"].dropna()
                row["NTproBNP_med"] = round(float(sb.median()), 0) if len(sb) else None
            prof_rows.append(row)
    pd.DataFrame(prof_rows).to_csv(os.path.join(OUT_DIR, "TableS2_Emission_Profiles_MIMIC_eICU.csv"), index=False)

    # 4. Transition matrices
    def emp_tm(df_c, mask=None):
        sub = df_c.dropna(subset=["next_state"])
        if mask is not None:
            sub = sub[mask.loc[sub.index]]
        mat = np.zeros((4, 4))
        for s0 in range(4):
            ss = sub[sub["state"] == s0]
            if len(ss) > 0:
                for s1 in range(4):
                    mat[s0, s1] = (ss["next_state"] == s1).mean()
        return mat

    T_m_all, T_m_lib, T_m_res = emp_tm(m_df), emp_tm(m_df, m_df["A_gt500"] == 1), emp_tm(m_df, m_df["A_gt500"] == 0)
    T_e_all, T_e_lib, T_e_res = emp_tm(e_df), emp_tm(e_df, e_df["A_gt500"] == 1), emp_tm(e_df, e_df["A_gt500"] == 0)
    r_trans, p_trans = stats.pearsonr(T_m_all.flatten(), T_e_all.flatten())
    print(f"  Transition concordance (MIMIC vs eICU): r = {r_trans:.3f} (p = {p_trans:.2e})", flush=True)

    tr_rows = []
    for label, mat in [
        ("MIMIC-IV Overall", T_m_all), ("MIMIC-IV Liberal (>500mL)", T_m_lib), ("MIMIC-IV Restrictive (<=500mL)", T_m_res),
        ("eICU-CRD Overall", T_e_all), ("eICU-CRD Liberal (>500mL)", T_e_lib), ("eICU-CRD Restrictive (<=500mL)", T_e_res),
    ]:
        for s0 in range(4):
            tr_rows.append({"Cohort_Stratum": label, "From_State": state_short[s0],
                            "To_Q1": round(float(mat[s0, 0]), 3), "To_Q2": round(float(mat[s0, 1]), 3),
                            "To_Q3": round(float(mat[s0, 2]), 3), "To_Q4": round(float(mat[s0, 3]), 3)})
    pd.DataFrame(tr_rows).to_csv(os.path.join(OUT_DIR, "TableS3_Transition_Matrices.csv"), index=False)

    occ_m = {str(ep): [round(float((m_df[m_df["epoch"] == ep]["state"] == k).mean()), 4) for k in range(4)] for ep in range(12)}
    occ_e = {str(ep): [round(float((e_df[e_df["epoch"] == ep]["state"] == k).mean()), 4) for k in range(4)] for ep in range(12)}

    # 5. State-stratified AIPW counterfactual fluid effects
    print("\n--- State-Stratified Counterfactual Fluid Effects (>500mL vs <=500mL) ---", flush=True)
    aipw_rows = []
    love_data = {}
    for coh_name, df_c in [("MIMIC-IV", m_df), ("eICU-CRD", e_df)]:
        for k in range(4):
            sub = df_c[df_c["state"] == k]
            rm = crossfit_aipw_state(sub, "A_gt500", "mort_28d", is_binary=True)
            rf = crossfit_aipw_state(sub, "A_gt500", "next_is_ft_neg", is_binary=True)
            rp = crossfit_aipw_state(sub, "A_gt500", "delta_pf_next", is_binary=False)
            ra = crossfit_aipw_state(sub, "A_gt500", "aki_7d", is_binary=True) if "aki_7d" in sub.columns else None
            if rm:
                smd_det = rm.pop("_smd_detail")
                if coh_name == "MIMIC-IV":
                    love_data[state_short[k]] = smd_det
                print(f"  {coh_name:8s} {state_short[k]:12s} | Mort28 RD={rm['ate']*100:+5.2f}% ({rm['ci_lo']*100:+.2f} to {rm['ci_hi']*100:+.2f}%, p={rm['p_value']:.3g}, E={rm['e_value']}) | NextFT- RD={rf['ate']*100:+5.2f}% | dPF={rp['ate']:+.1f}", flush=True)
                aipw_rows.append({"Cohort": coh_name, "State": state_short[k], "State_idx": k, "Outcome": "mort_28d", **rm})
            if rf:
                rf.pop("_smd_detail", None)
                aipw_rows.append({"Cohort": coh_name, "State": state_short[k], "State_idx": k, "Outcome": "next_is_ft_neg", **rf})
            if rp:
                rp.pop("_smd_detail", None)
                aipw_rows.append({"Cohort": coh_name, "State": state_short[k], "State_idx": k, "Outcome": "delta_pf_next", **rp})
            if ra:
                ra.pop("_smd_detail", None)
                aipw_rows.append({"Cohort": coh_name, "State": state_short[k], "State_idx": k, "Outcome": "aki_7d", **ra})

    aipw_df = pd.DataFrame(aipw_rows)
    aipw_df.to_csv(os.path.join(OUT_DIR, "TableS4_State_Fluid_Effects_AIPW.csv"), index=False)

    # Pooled RE meta-analysis
    pooled_mort = []
    for k in range(4):
        sm = aipw_df[(aipw_df["Cohort"] == "MIMIC-IV") & (aipw_df["State_idx"] == k) & (aipw_df["Outcome"] == "mort_28d")]
        se = aipw_df[(aipw_df["Cohort"] == "eICU-CRD") & (aipw_df["State_idx"] == k) & (aipw_df["Outcome"] == "mort_28d")]
        if len(sm) == 1 and len(se) == 1:
            yi = np.array([sm["ate"].iloc[0], se["ate"].iloc[0]])
            vi = np.array([sm["se"].iloc[0] ** 2, se["se"].iloc[0] ** 2])
            wi_fe = 1.0 / vi
            mu_fe = np.sum(wi_fe * yi) / np.sum(wi_fe)
            Q = float(np.sum(wi_fe * (yi - mu_fe) ** 2))
            c_val = float(np.sum(wi_fe) - np.sum(wi_fe ** 2) / np.sum(wi_fe))
            tau2 = max(0.0, (Q - 1.0) / c_val) if c_val > 0 else 0.0
            wi_re = 1.0 / (vi + tau2)
            mu_re = float(np.sum(wi_re * yi) / np.sum(wi_re))
            se_re = float(math.sqrt(1.0 / np.sum(wi_re)))
            i2 = max(0.0, (Q - 1.0) / Q * 100.0) if Q > 0 else 0.0
            pval = float(2.0 * (1.0 - stats.norm.cdf(abs(mu_re / se_re))))
            pooled_mort.append({
                "State": state_short[k], "State_idx": k,
                "pooled_rd": round(mu_re, 4), "se": round(se_re, 4),
                "ci_lo": round(mu_re - 1.96 * se_re, 4), "ci_hi": round(mu_re + 1.96 * se_re, 4),
                "p_value": pval, "I2_pct": round(i2, 1),
            })

    # Sensitivity thresholds
    sens_rows = []
    for thr_col, thr_label in [("A_gt250", ">250 mL/6h"), ("A_gt500", ">500 mL/6h (Primary)"), ("A_gt1000", ">1,000 mL/6h")]:
        for k in range(4):
            for cname, df_c in [("MIMIC-IV", m_df), ("eICU-CRD", e_df)]:
                res = crossfit_aipw_state(df_c[df_c["state"] == k], thr_col, "mort_28d", is_binary=True)
                if res:
                    res.pop("_smd_detail", None)
                    sens_rows.append({"Cohort": cname, "Threshold": thr_label, "State": state_short[k], **res})
    pd.DataFrame(sens_rows).to_csv(os.path.join(OUT_DIR, "TableS5_Sensitivity_Fluid_Thresholds.csv"), index=False)

    # Subgroups
    subgrp_rows = []
    for k in range(4):
        for sname, cond in [("CVP Measured", m_df["cvp"].notna()), ("Pulmonary Sepsis", m_df["inf_pulm"] == 1), ("Non-Pulmonary Sepsis", m_df["inf_pulm"] == 0)]:
            res = crossfit_aipw_state(m_df[(m_df["state"] == k) & cond], "A_gt500", "mort_28d", is_binary=True)
            if res:
                res.pop("_smd_detail", None)
                subgrp_rows.append({"Cohort": "MIMIC-IV", "Subgroup": sname, "State": state_short[k], **res})
    pd.DataFrame(subgrp_rows).to_csv(os.path.join(OUT_DIR, "TableS6_Subgroup_CVP_and_Pulmonary.csv"), index=False)

    # Baseline Table 1
    def build_t1(df_c, coh_name):
        pt = df_c[df_c["epoch"] == 0].copy()
        vars_cont = [("age", "Age (years)"), ("weight_kg", "Weight (kg)"), ("icu_los_days", "ICU LOS (days)"),
                     ("lactate", "Baseline Lactate (mmol/L)"), ("map", "Baseline MAP (mmHg)"),
                     ("uop_ml_kg_h", "Baseline UOP (mL/kg/h)"), ("pf_ratio", "Baseline P/F (mmHg)"),
                     ("cvp", "Baseline CVP (mmHg)"), ("in_fluid_6h_ml", "0–6h Fluid Input (mL)")]
        vars_bin = [("sex_male", "Male sex"), ("chf", "Heart failure"), ("ckd", "Chronic kidney disease"),
                    ("copd", "COPD"), ("cirrhosis", "Cirrhosis"), ("diabetes", "Diabetes"),
                    ("inf_pulm", "Pulmonary source"), ("inf_abd", "Abdominal source"), ("inf_uti", "UTI source"),
                    ("mort_28d", "28-day mortality"), ("mort_hosp", "Hospital mortality")]
        if "aki_7d" in pt.columns:
            vars_bin.append(("aki_7d", "7-day AKI progression"))
        rows = []
        for col, lbl in vars_cont:
            if col not in pt.columns: continue
            r = {"Cohort": coh_name, "Variable": lbl, "Overall": f"{pt[col].median():.1f} ({pt[col].quantile(0.25):.1f}–{pt[col].quantile(0.75):.1f})"}
            for k in range(4):
                s = pt[pt["state"] == k][col].dropna()
                r[state_short[k]] = f"{s.median():.1f} ({s.quantile(0.25):.1f}–{s.quantile(0.75):.1f})" if len(s) else "NA"
            rows.append(r)
        for col, lbl in vars_bin:
            if col not in pt.columns: continue
            sa = pt[col].dropna()
            r = {"Cohort": coh_name, "Variable": lbl, "Overall": f"{int(sa.sum())} ({100*sa.mean():.1f}%)"}
            for k in range(4):
                s = pt[pt["state"] == k][col].dropna()
                r[state_short[k]] = f"{int(s.sum())} ({100*s.mean():.1f}%)" if len(s) else "NA"
            rows.append(r)
        return rows

    pd.DataFrame(build_t1(m_df, "MIMIC-IV") + build_t1(e_df, "eICU-CRD")).to_csv(os.path.join(OUT_DIR, "Table1_Baseline_Characteristics.csv"), index=False)

    bundle = {
        "strobe": strobe,
        "state_names": state_names, "state_short": state_short,
        "emission_cols": EMISSION_COLS,
        "mimic_ref_stats": m_stats,
        "hmm_model_selection": bic_rows,
        "hmm_k4_means_z": best_k4.means.tolist(),
        "hmm_k4_vars_z": best_k4.vars.tolist(),
        "hmm_k4_pi": best_k4.pi.tolist(),
        "hmm_k4_A": best_k4.A.tolist(),
        "perf_scores": perf_scores, "cong_scores": cong_scores,
        "mimic_switch_pct": round(m_sw_pct, 1), "mimic_switch_med": round(m_sw_med, 1),
        "eicu_switch_pct": round(e_sw_pct, 1), "eicu_switch_med": round(e_sw_med, 1),
        "trans_concordance_r": round(float(r_trans), 3), "trans_concordance_p": float(p_trans),
        "T_mimic_all": T_m_all.tolist(), "T_mimic_lib": T_m_lib.tolist(), "T_mimic_res": T_m_res.tolist(),
        "T_eicu_all": T_e_all.tolist(), "T_eicu_lib": T_e_lib.tolist(), "T_eicu_res": T_e_res.tolist(),
        "occupancy_mimic": occ_m, "occupancy_eicu": occ_e,
        "emission_profiles": prof_rows,
        "aipw_effects": aipw_rows,
        "pooled_mort_rd": pooled_mort,
        "sensitivity_thresholds": sens_rows,
        "subgroups": subgrp_rows,
        "love_data_mimic": love_data,
    }
    with open(os.path.join(OUT_DIR, "d2_verified_bundle.json"), "w") as f:
        json.dump(bundle, f, indent=2)

    print(f"\n=== ALL DONE IN {time.time()-t0:.1f}s ===", flush=True)
    print("Pooled random-effects meta-analysis (28-day mortality RD, >500mL vs <=500mL):")
    for p in pooled_mort:
        print(f"  {p['State']:12s}: RD={p['pooled_rd']*100:+5.2f}% (95% CI {p['ci_lo']*100:+.2f} to {p['ci_hi']*100:+.2f}%, p={p['p_value']:.3g}, I2={p['I2_pct']:.1f}%)")


if __name__ == "__main__":
    main()
