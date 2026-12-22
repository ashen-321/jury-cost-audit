#!/usr/bin/env python3
"""Analysis of the JudgeBench judge panels (raw outputs produced by run_panel.py).

Panels
  main   : the newest general-purpose model of each of eight vendors that the account could call (main results)
  second : four smaller or older models, three of them from vendors that are also in the main panel
  all    : the union (12 judges), used for the vendor and cost comparisons

Channels
  critic[m]    : order-averaged logit of the judge's stated probability that response A is correct
  recompute[m] : +1 / 0 / -1, the blind solver's extracted final answer equals A's / neither / B's
Each channel is mapped to a log-likelihood ratio by Platt scaling (one slope, no intercept: the
order-averaged score is antisymmetric under swapping A and B), fitted on calibration folds only.

Validation unit: the 620 response pairs come from 528 distinct questions (92 questions have two pairs).
Folds, calibration splits and bootstrap resamples are drawn by question, so that the two pairs of a
question are never separated.

usage: python3 -I analyze_panel.py --data ../data/judgebench --raw ../results/raw --out ../results
"""
import argparse
import itertools
import json
import os
import re
import sys

import numpy as np
from scipy.special import expit, log_expit, logit
from scipy.stats import norm, rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from answers import answer_format, extract, parse_p1, recompute_vote  # noqa: E402

MAIN = ["gpt-6.1-sol", "claude-sonnet-5.5", "kimi-k2.5", "glm-5", "deepseek-v3.2", "mistral-large-3", "qwen3-next-80b", "nova-2-lite"]
SECOND = ["claude-haiku-4.5", "gpt-oss-120b", "glm-4.7", "gemma-3-27b"]
ALL = MAIN + SECOND
CAP = float(np.log(20.0))
SEED = 20261116
LABEL_SPLITS = 1000       # random calibration sets per size in the label-efficiency table
GROUP = {"mmlu": "knowledge", "livebench-reasoning": "reasoning", "livebench-math": "math", "livecodebench": "coding"}


# ----------------------------------------------------------------------------- loading
def load_items(data_dir):
    items = []
    for split in ("gpt", "claude"):
        with open(os.path.join(data_dir, f"{split}.jsonl"), encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                r["split"] = split
                r["group"] = GROUP["mmlu" if r["source"].startswith("mmlu") else r["source"]]
                items.append(r)
    qid = {}
    for r in items:                           # one id per distinct question text (whitespace-normalized)
        r["qid"] = qid.setdefault(re.sub(r"\s+", " ", r["question"]).strip(), len(qid))
    return items


def load_panel(items, raw_dir, tags):
    """Latest record wins per (pair, task, order); token totals include failed first attempts and repairs.
    The probability is parsed again from the stored reply with answers.parse_p1, so that a correction of the
    parser applies to judgments that were collected before it; `reparsed` marks final judgments whose value
    differs from the one stored at run time."""
    idx = {it["pair_id"]: i for i, it in enumerate(items)}
    n, M = len(items), len(tags)
    P = np.full((M, n, 2), np.nan)            # stated P(Response 1 correct), orders AB and BA
    P_run = np.full((M, n, 2), np.nan)        # the value stored at run time (earlier parser), kept to report the effect of the correction
    V = np.zeros((M, n))                      # recomputation vote
    solved = np.zeros((M, n), bool)
    src = np.zeros((M, n, 2), int)            # call that produced the final judgment: 1 first call, 2 answer-only retry, 3 repair call
    reparsed = np.zeros((M, n, 2), bool)
    truncated = np.zeros((M, n, 2), bool)     # the reply that holds the final judgment ended at the output limit
    provisional = np.zeros((M, n, 2), bool)   # re-parsed only because of the rule for replies that ended at the output limit
    tok = {t: {"critic_in": 0, "critic_out": 0, "solve_in": 0, "solve_out": 0, "retries": 0, "repairs": 0, "cache_read": 0, "cache_write": 0} for t in tags}
    for m, tag in enumerate(tags):
        path = os.path.join(raw_dir, f"{tag}.jsonl")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if "error" in r or r["pair_id"] not in idx:
                    continue
                i = idx[r["pair_id"]]
                t_in = (r.get("in_tok") or 0) + (r.get("cache_read") or 0) + (r.get("cache_write") or 0)
                t_out = r.get("out_tok") or 0
                tok[tag]["repairs"] += bool(r.get("repair"))
                if r["task"] == "critic":
                    o = 0 if r["order"] == "AB" else 1
                    cut = r.get("stop") in ("max_tokens", "length")
                    p1 = parse_p1(r.get("text"), cut_off=cut)
                    P[m, i, o] = np.nan if p1 is None else p1
                    P_run[m, i, o] = np.nan if r.get("p1") is None else r["p1"]
                    reparsed[m, i, o] = p1 != r.get("p1")
                    provisional[m, i, o] = p1 != r.get("p1") and parse_p1(r.get("text")) == r.get("p1")
                    truncated[m, i, o] = cut
                    tok[tag]["cache_read"] += r.get("cache_read") or 0
                    tok[tag]["cache_write"] += r.get("cache_write") or 0
                    src[m, i, o] = 3 if r.get("repair") else int(r.get("attempt", 1))
                    tok[tag]["critic_in"] += t_in
                    tok[tag]["critic_out"] += t_out
                    tok[tag]["retries"] += r.get("attempt", 1) == 2
                else:
                    it = items[i]
                    V[m, i] = recompute_vote(r.get("text", ""), it["response_A"], it["response_B"], it["question"])
                    solved[m, i] = True
                    tok[tag]["solve_in"] += t_in
                    tok[tag]["solve_out"] += t_out
    return P, V, solved, tok, src, reparsed, truncated, P_run, provisional


# ----------------------------------------------------------------------------- fitting helpers
def platt(m, ridge=1e-3):
    """Slope a >= 0 maximizing sum log sigma(a * m); m = raw score oriented toward the true label."""
    a = 1.0
    for _ in range(200):
        p = expit(-a * m)
        g = -(m * p).sum() + ridge * a
        h = (m * m * p * (1 - p)).sum() + ridge
        a_new = float(np.clip(a - g / h, 0.0, 50.0))
        if abs(a_new - a) < 1e-10:
            return a_new
        a = a_new
    return a


def logreg(X, s, ridge=1.0):
    """No-intercept logistic regression (stacking weights) with an L2 penalty."""
    k = X.shape[1]
    w = np.full(k, 0.1)
    for _ in range(200):
        p = expit(-s * (X @ w))
        g = -(X * (s * p)[:, None]).sum(0) + ridge * w
        hess = (X * (p * (1 - p))[:, None]).T @ X + ridge * np.eye(k)
        step = np.linalg.solve(hess, g)
        w = w - step
        if np.abs(step).max() < 1e-9:
            break
    return w


def corr_from_cov(C):
    C = np.atleast_2d(C)
    sd = np.sqrt(np.clip(np.diag(C), 1e-12, None))
    R = C / np.outer(sd, sd)
    np.fill_diagonal(R, 1.0)
    return R


def within_label_corr(X, s):
    """Correlation of label-oriented scores s*X: the residual correlation within label, pooled over both labels."""
    return corr_from_cov(np.cov(X * s[:, None], rowvar=False))


def mixture_corr(X):
    """Correlation computed without conditioning on the label (scores are antisymmetric, so the mean is 0)."""
    return corr_from_cov(X.T @ X / len(X))


def n_eff(R):
    return R.shape[0] ** 2 / R.sum()


def mean_offdiag(R):
    k = R.shape[0]
    return float((R.sum() - k) / (k * (k - 1))) if k > 1 else float("nan")


def nll_of(L, s):
    return float(-log_expit(s * L).mean())


def acc_of(L, s):
    return float(np.where(L == 0, 0.5, s * L > 0).mean())


def ece_of(L, s, bins=10):
    p_true = expit(s * L)
    conf = np.maximum(p_true, 1 - p_true)
    correct = np.where(L == 0, 0.5, (s * L > 0).astype(float))
    idx = np.minimum(((conf - 0.5) * 2 * bins).astype(int), bins - 1)
    return float(sum((idx == b).mean() * abs(conf[idx == b].mean() - correct[idx == b].mean()) for b in range(bins) if (idx == b).any()))


def acc_strict(L, s):
    """Accuracy when a tie (aggregate exactly zero) is counted as an error. acc_of counts it as half correct."""
    return float((s * L > 0).mean())


def metrics(L, s):
    p_true = expit(s * L)
    return {"acc": acc_of(L, s), "acc_strict": acc_strict(L, s), "nll": nll_of(L, s), "brier": float(np.mean((1 - p_true) ** 2)), "ece": ece_of(L, s),
            "slope": platt(s * L, ridge=1e-6)}


def auroc(x, s):
    r = rankdata(np.r_[x[s > 0], x[s < 0]])
    n1, n0 = (s > 0).sum(), (s < 0).sum()
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ci(v):
    return [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])]


# ----------------------------------------------------------------------------- resampling by question
def fold_ids(groups, folds, rng):
    """Fold index per row; all rows of a question share a fold."""
    ug, inv = np.unique(groups, return_inverse=True)
    f = np.empty(len(ug), int)
    f[rng.permutation(len(ug))] = np.arange(len(ug)) % folds
    return f[inv]


def grouped_perm(groups, rng):
    """Row order in which the questions come in random order and the rows of a question are adjacent."""
    ug, inv = np.unique(groups, return_inverse=True)
    return np.argsort(rng.permutation(len(ug))[inv], kind="stable")


def cut(perm, groups, pos):
    """Smallest cut position >= pos that does not separate two rows of one question."""
    while 0 < pos < len(perm) and groups[perm[pos]] == groups[perm[pos - 1]]:
        pos += 1
    return pos


def cluster_boot(groups, boot, rng):
    """Bootstrap resamples of questions: a list of row-index arrays (their lengths differ slightly)."""
    ug, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == j) for j in range(len(ug))]
    return [np.concatenate([members[j] for j in rng.integers(0, len(ug), len(ug))]) for _ in range(boot)]


# ----------------------------------------------------------------------------- aggregators
def aggregate(Xtr, s_tr, Xte, fixed=None):
    """Fit everything on the calibration fold; return test-fold aggregates (log-odds that A is correct).
    fixed: column of a judge whose identity is given in advance (reported next to the judges selected on the fold)."""
    k = Xtr.shape[1]
    a = np.array([platt(s_tr * Xtr[:, i]) for i in range(k)])
    Ltr, Lte = Xtr * a, Xte * a
    Mtr = Ltr * s_tr[:, None]
    mu = Mtr.mean(0)
    C = np.atleast_2d(np.cov(Mtr, rowvar=False))
    R = corr_from_cov(C)
    ne = n_eff(R)
    S_tr, S_te = Ltr.sum(1), Lte.sum(1)
    sq = np.sqrt(np.clip(mu, 0.0, None))
    c_sw = mu.sum() / max(sq @ R @ sq, 1e-12)        # strength-weighted form: kappa * N_eff / k
    c_cov = 2 * mu.sum() / max(C.sum(), 1e-12)       # same quantity from raw second moments (Gaussian identity assumed)
    c_ml = platt(s_tr * S_tr)                        # same ridge as the slopes of the judges
    tau = CAP * np.sqrt(ne)
    best = int(np.argmin([nll_of(Ltr[:, i], s_tr) for i in range(k)]))          # single judge with the lowest calibration NLL
    acc_tr = np.array([acc_of(Ltr[:, i], s_tr) for i in range(k)])
    best_acc = int(np.argmax(acc_tr))                                           # single judge with the highest calibration accuracy; of several, the first
    votes = (Xte > 0).sum(1) + 0.5 * (Xte == 0).sum(1)
    out = {"best_single": Lte[:, best], "best_acc_single": Lte[:, best_acc], "majority": np.log((votes + 1) / (k - votes + 1)), "mean": S_te / k, "naive_sum": S_te,
           "ess": ne / k * S_te, "ess_softcap": tau * np.tanh(ne / k * S_te / tau), "ess_sw": c_sw * S_te, "ess_cov": c_cov * S_te,
           "sum_ml": c_ml * S_te,
           "stacking": Lte @ logreg(Ltr, s_tr),
           "gauss_bayes": Lte @ (2 * np.linalg.solve(C + 1e-2 * np.trace(C) / k * np.eye(k), mu))}
    if fixed is not None:
        out["fixed_single"] = Lte[:, fixed]
    return out, {"n_eff": ne, "c_corr": ne / k, "c_sw": c_sw, "kappa": c_sw / (ne / k), "c_cov": c_cov, "c_ml": c_ml, "best": best, "best_acc": best_acc, "best_acc_tied": [int(i) for i in np.flatnonzero(acc_tr == acc_tr.max())]}


def crossfit(X, s, reps, folds, rng, groups, fixed=None, picks=None):
    """picks: a list that receives, per fold, the judge selected by NLL, the judge selected by accuracy and the size of the test fold."""
    n = len(s)
    preds = {}
    for r in range(reps):
        fid = fold_ids(groups, folds, rng)
        for f in range(folds):
            te, tr = np.flatnonzero(fid == f), np.flatnonzero(fid != f)
            out, info = aggregate(X[tr], s[tr], X[te], fixed)
            if picks is not None:
                picks.append((info["best"], info["best_acc"], len(te), info["best_acc_tied"]))
            for name, L in out.items():
                preds.setdefault(name, np.zeros((reps, n)))[r, te] = L
    return preds


class SubsetEvaluator:
    """Cross-fitted evaluation of every subset of a set of channels, with per-fold quantities computed once."""

    def __init__(self, X, s, reps, folds, rng, groups):
        self.X, self.s, self.reps = X, s, reps
        self.folds = []
        for r in range(reps):
            fid = fold_ids(groups, folds, rng)
            for f in range(folds):
                te, tr = np.flatnonzero(fid == f), np.flatnonzero(fid != f)
                a = np.array([platt(s[tr] * X[tr, i]) for i in range(X.shape[1])])
                Ltr = X[tr] * a
                Mtr = Ltr * s[tr][:, None]
                self.folds.append((r, tr, te, Ltr, X[te] * a, Mtr.mean(0), np.atleast_2d(np.cov(Mtr, rowvar=False))))

    def evaluate(self, T, full=True):
        T = list(T)
        k, n, s = len(T), len(self.s), self.s
        L = {nm: np.zeros((self.reps, n)) for nm in (("naive_sum", "ess", "sum_ml") if full else ("naive_sum", "sum_ml"))}
        for r, tr, te, Ltr, Lte, mu, C in self.folds:
            S_tr, S_te = Ltr[:, T].sum(1), Lte[:, T].sum(1)
            L["naive_sum"][r, te] = S_te
            L["sum_ml"][r, te] = platt(s[tr] * S_tr) * S_te
            if full:
                L["ess"][r, te] = n_eff(corr_from_cov(C[np.ix_(T, T)])) / k * S_te
        out = {"acc": float(np.mean([acc_of(L["naive_sum"][r], s) for r in range(self.reps)])),
               "acc_strict": float(np.mean([acc_strict(L["naive_sum"][r], s) for r in range(self.reps)]))}
        for nm, v in L.items():
            out[f"nll_{nm}"] = float(np.mean([nll_of(v[r], s) for r in range(self.reps)]))
            out[f"ece_{nm}"] = float(np.mean([ece_of(v[r], s) for r in range(self.reps)]))
        return out


# ----------------------------------------------------------------------------- blocks
def corr_block(X, s, group, rng, tags, qid, boot=2000):
    n, M = X.shape
    Rw, Rm = within_label_corr(X, s), mixture_corr(X)
    b = []
    for bi in cluster_boot(qid, boot, rng):
        r1, r2 = within_label_corr(X[bi], s[bi]), mixture_corr(X[bi])
        b.append((mean_offdiag(r1), n_eff(r1), mean_offdiag(r2), n_eff(r2)))
    b = np.array(b)
    off = Rw[~np.eye(M, dtype=bool)]
    out = {"R_within": Rw.round(4).tolist(), "R_mixture": Rm.round(4).tolist(), "rho_within": mean_offdiag(Rw), "rho_within_ci": ci(b[:, 0]),
           "n_eff": float(n_eff(Rw)), "n_eff_ci": ci(b[:, 1]), "rho_mixture": mean_offdiag(Rm), "rho_mixture_ci": ci(b[:, 2]),
           "n_eff_mixture": float(n_eff(Rm)), "n_eff_mixture_ci": ci(b[:, 3]), "rho_min": float(off.min()), "rho_max": float(off.max()),
           "by_group": {}}
    out["precision"] = []
    for n_sub in (50, 100, 200, 400):
        est = []
        for _ in range(500):
            idx = rng.choice(n, size=n_sub, replace=False)
            est.append(n_eff(within_label_corr(X[idx], s[idx])))
        out["precision"].append({"n": n_sub, "n_eff_mean": float(np.mean(est)), "n_eff_sd": float(np.std(est)),
                                 "n_eff_p05": float(np.percentile(est, 5)), "n_eff_p95": float(np.percentile(est, 95))})
    i_max, j_max = np.unravel_index(np.argmax(Rw - 2 * np.eye(M)), Rw.shape)
    out["max_pair"] = [tags[int(i_max)], tags[int(j_max)], float(Rw[i_max, j_max])]
    for g in sorted(set(group)):
        mk = group == g
        Rg = within_label_corr(X[mk], s[mk])
        out["by_group"][g] = {"n": int(mk.sum()), "rho_within": mean_offdiag(Rg), "n_eff": float(n_eff(Rg)),
                              "acc": {t: acc_of(X[mk, m], s[mk]) for m, t in enumerate(tags)}}
    return out


def aggregator_block(X, s, rng, reps, folds, qid, boot=2000):
    n, M = X.shape
    top = int(np.argmax([acc_of(X[:, i], s) for i in range(M)]))                 # the most accurate judge, used on its own
    picks = []
    preds = crossfit(X, s, reps, folds, rng, qid, fixed=top, picks=picks)
    w = np.array([p_[2] for p_ in picks], float)                               # share of the held-out pairs judged by each judge
    share = {nm: [float(w[np.array([p_[j] for p_ in picks]) == i].sum() / w.sum()) for i in range(M)]
             for j, nm in enumerate(("best_single", "best_acc_single"))}
    bidx = cluster_boot(qid, boot, rng)
    bmean = lambda v: np.array([v[bi].mean() for bi in bidx])  # noqa: E731
    summ = {}
    for name, L in preds.items():
        ms = [metrics(L[r], s) for r in range(reps)]
        summ[name] = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
        summ[name]["acc_fold_se"] = float(np.std([m["acc"] for m in ms], ddof=1) / np.sqrt(reps))      # standard error of the mean over fold draws
        summ[name]["nll_fold_se"] = float(np.std([m["nll"] for m in ms], ddof=1) / np.sqrt(reps))
        correct = np.where(L == 0, 0.5, (s * L > 0).astype(float)).mean(0)        # per pair, mean over repetitions
        loss = (-log_expit(s * L)).mean(0)
        summ[name]["acc_ci"] = ci(bmean(correct))
        summ[name]["nll_ci"] = ci(bmean(loss))
        summ[name]["max_loss"] = float((-log_expit(s * L)).max(1).mean())
    paired = {}

    def half(L_):
        return np.where(L_ == 0, 0.5, (s * L_ > 0).astype(float)).mean(0)

    def strict(L_):
        return (s * L_ > 0).astype(float).mean(0)

    def diff(d):
        return {"mean": float(d.mean()), "ci": ci(bmean(d))}
    for x, y in (("naive_sum", "ess"), ("ess_softcap", "ess"), ("ess_sw", "ess"), ("ess_cov", "ess"), ("ess", "sum_ml"), ("ess", "stacking"),
                 ("best_single", "ess"), ("best_single", "stacking"), ("fixed_single", "ess"), ("fixed_single", "stacking")):
        paired[f"{x}_minus_{y}"] = diff((-log_expit(s * preds[x]) + log_expit(s * preds[y])).mean(0))
    paired["acc_stacking_minus_best_single"] = diff(half(preds["stacking"]) - half(preds["best_single"]))
    paired["acc_pooled_minus_best_single"] = diff(half(preds["naive_sum"]) - half(preds["best_single"]))
    top_half = np.where(X[:, top] == 0, 0.5, (s * X[:, top] > 0).astype(float))
    top_strict = (s * X[:, top] > 0).astype(float)
    for nm in ("stacking", "naive_sum", "gauss_bayes"):
        paired[f"acc_{nm}_minus_top_judge"] = diff(half(preds[nm]) - top_half)
        paired[f"acc_{nm}_minus_top_judge_strict"] = diff(strict(preds[nm]) - top_strict)
    for nm in ("stacking", "naive_sum", "gauss_bayes"):                         # against the judge selected on the calibration folds
        paired[f"acc_{nm}_minus_best_acc_single"] = diff(half(preds[nm]) - half(preds["best_acc_single"]))
        paired[f"acc_{nm}_minus_best_acc_single_strict"] = diff(strict(preds[nm]) - strict(preds["best_acc_single"]))
    top_info = {"index": top, "acc": float(top_half.mean()), "acc_strict": float(top_strict.mean()), "tie_rate": float((X[:, top] == 0).mean())}

    def scales(Xb, sb):
        _, info = aggregate(Xb, sb, Xb[:2])
        return info["c_corr"], info["c_sw"], info["c_cov"], info["c_ml"], info["kappa"]
    full = scales(X, s)
    bs = np.array([scales(X[bi], s[bi]) for bi in bidx[:1000]])
    sf_n_boot = len(bs)
    sf = {"c_corr": float(full[0]), "c_corr_ci": ci(bs[:, 0]), "c_sw": float(full[1]), "c_sw_ci": ci(bs[:, 1]), "c_cov": float(full[2]),
          "c_cov_ci": ci(bs[:, 2]), "c_ml": float(full[3]), "c_ml_ci": ci(bs[:, 3]), "kappa": float(full[4]), "kappa_ci": ci(bs[:, 4]),
          "ratio_corr_over_ml_ci": ci(bs[:, 0] / bs[:, 3])}
    a_all = np.array([platt(s * X[:, i]) for i in range(M)])
    Mall = X * a_all * s[:, None]
    sf["var_over_mean"] = [float(v) for v in Mall.var(0, ddof=1) / Mall.mean(0)]
    label_eff = []
    names = ("naive_sum", "ess", "ess_sw", "sum_ml", "stacking", "gauss_bayes", "best_single")
    for n_cal in (25, 50, 100, 200, 400):
        acc_ = {nm: [] for nm in names}
        sep_judge, sep_sum = 0, 0
        for _ in range(LABEL_SPLITS):
            perm = grouped_perm(qid, rng)
            m_cal = cut(perm, qid, n_cal)                    # n_cal pairs, or one more if the cut would split a question
            out, _ = aggregate(X[perm[:m_cal]], s[perm[:m_cal]], X[perm[m_cal:]])
            Mc = X[perm[:m_cal]] * s[perm[:m_cal]][:, None]
            sep_judge += bool((Mc.min(0) >= 0).any())        # a judge without an error on the calibration set: its likelihood has no finite maximum
            sep_sum += bool((Mc * np.array([platt(Mc[:, i]) for i in range(M)])).sum(1).min() >= 0)
            for nm in names:
                acc_[nm].append(nll_of(out[nm], s[perm[m_cal:]]))
        label_eff.append({"n_cal": n_cal, "splits": LABEL_SPLITS, "share_sets_with_errorless_judge": sep_judge / LABEL_SPLITS,
                          "share_sets_with_separated_sum": sep_sum / LABEL_SPLITS, **{nm: float(np.mean(v)) for nm, v in acc_.items()},
                          "median": {nm: float(np.median(v)) for nm, v in acc_.items()}})
    sf["n_boot"] = sf_n_boot
    return {"summary": summ, "paired": paired, "scale_factors": sf, "label_efficiency": label_eff, "top_judge": top_info, "selected_share": share,
            "selected_ties": {"folds": len(picks), "folds_with_tie": int(sum(len(p_[3]) > 1 for p_ in picks)),
                              "tied_judges": sorted({i for p_ in picks if len(p_[3]) > 1 for i in p_[3]})}}


def subset_block(X, s, acc1, rng, reps, folds, tags, qid):
    n, M = X.shape
    acc1_strict = np.array([acc_strict(X[:, m], s) for m in range(M)])
    ev = SubsetEvaluator(X, s, reps, folds, rng, qid)
    a_full = np.array([platt(s * X[:, m]) for m in range(M)])
    Mfull = X * a_full * s[:, None]
    C_f = np.atleast_2d(np.cov(Mfull, rowvar=False))
    z1 = norm.ppf(np.clip(acc1, 0.501, 0.999))
    subsets = []
    for j in range(1, M + 1):
        for T in itertools.combinations(range(M), j):
            T = list(T)
            e = ev.evaluate(T)
            RT = corr_from_cov(C_f[np.ix_(T, T)])
            zT = z1[T]
            aT = zT                                          # a_i = sqrt(mu_i) is proportional to z_i = sqrt(mu_i / 2)
            subsets.append({"members": T, "k": j, **e, "n_eff": float(n_eff(RT)),
                            "kappa": float((aT @ aT) * RT.sum() / (j * (aT @ RT @ aT))),
                            "acc_pred_neff": float(norm.cdf(np.sqrt(n_eff(RT)) * np.sqrt(np.mean(zT ** 2)))),      # Eq. (4) with the r.m.s. z
                            "acc_pred_sw": float(norm.cdf(zT @ zT / np.sqrt(zT @ RT @ zT))),                        # strength-weighted version
                            "acc_pred_indep": float(norm.cdf(np.sqrt(zT @ zT))),                                    # same law with Sigma = I
                            "acc_best_member": float(acc1[T].max()), "acc_mean_member": float(acc1[T].mean()),
                            "acc_best_member_strict": float(acc1_strict[T].max())})
    by_k = []
    for j in range(1, M + 1):
        S_ = [x for x in subsets if x["k"] == j]
        mean = lambda key: float(np.mean([x[key] for x in S_]))  # noqa: E731
        by_k.append({"k": j, "n_subsets": len(S_), "acc_mean": mean("acc"), "acc_min": float(min(x["acc"] for x in S_)),
                     "acc_max": float(max(x["acc"] for x in S_)), "acc_best_member_mean": mean("acc_best_member"),
                     "acc_mean_member_mean": mean("acc_mean_member"), "n_eff_mean": mean("n_eff"),
                     "acc_pred_neff_mean": mean("acc_pred_neff"), "acc_pred_indep_mean": mean("acc_pred_indep"),
                     "acc_pred_sw_mean": mean("acc_pred_sw"),
                     "nll_naive_mean": mean("nll_naive_sum"), "nll_ess_mean": mean("nll_ess"),
                     "nll_sum_ml_mean": mean("nll_sum_ml"), "ece_naive_mean": mean("ece_naive_sum"), "ece_ess_mean": mean("ece_ess"),
                     "share_beating_best_member": float(np.mean([x["acc"] > x["acc_best_member"] + 1e-9 for x in S_])),
                     "share_below_best_member": float(np.mean([x["acc"] < x["acc_best_member"] - 1e-9 for x in S_])),
                     "share_beating_best_member_strict": float(np.mean([x["acc_strict"] > x["acc_best_member_strict"] + 1e-9 for x in S_])),
                     "share_below_best_member_strict": float(np.mean([x["acc_strict"] < x["acc_best_member_strict"] - 1e-9 for x in S_]))})
    multi = [x for x in subsets if x["k"] > 1]
    obs = np.array([x["acc"] for x in multi])
    law = {}
    for key in ("acc_pred_neff", "acc_pred_sw", "acc_pred_indep"):
        pred = np.array([x[key] for x in multi])
        law[f"{key}_mae"] = float(np.abs(pred - obs).mean())
        law[f"{key}_bias"] = float((pred - obs).mean())
        law[f"{key}_corr"] = float(np.corrcoef(pred, obs)[0, 1])
    law["best_member_mae"] = float(np.abs(np.array([x["acc_best_member"] for x in multi]) - obs).mean())   # baseline: a panel is as accurate as its best member
    kap = np.array([x["kappa"] for x in multi])
    law.update({"kappa_min": float(kap.min()), "kappa_max": float(kap.max()), "kappa_mean": float(kap.mean())})
    full = next(x for x in subsets if x["k"] == M)
    z_rms = float(np.sqrt(np.mean(z1 ** 2)))
    law.update({"full_pred": full["acc_pred_neff"], "full_obs": full["acc"], "z_rms": z_rms, "acc_rms_member": float(norm.cdf(z_rms)),
                "units_top_judge": float((z1.max() / z_rms) ** 2), "units_pooled_panel": float((norm.ppf(full["acc"]) / z_rms) ** 2)})
    # what one more judge does to a sub-panel
    by_set = {frozenset(x["members"]): x for x in subsets}
    add = {t: {"n": 0, "ess_worse": 0, "naive_worse": 0, "acc_lower": 0} for t in tags}
    for x in subsets:
        if x["k"] == M:
            continue
        for j in range(M):
            if j in x["members"]:
                continue
            y = by_set[frozenset(x["members"] + [j])]
            a_ = add[tags[j]]
            a_["n"] += 1
            a_["ess_worse"] += y["nll_ess"] > x["nll_ess"]
            a_["naive_worse"] += y["nll_naive_sum"] > x["nll_naive_sum"]
            a_["acc_lower"] += y["acc"] < x["acc"] - 1e-9
    tot = {k_: sum(v[k_] for v in add.values()) for k_ in ("n", "ess_worse", "naive_worse", "acc_lower")}
    top2 = set(int(i) for i in np.argsort(-acc1)[:2])
    strength = {}
    for nm, S_ in (("without_top2", [x for x in multi if not top2 & set(x["members"])]), ("with_top2", [x for x in multi if top2 & set(x["members"])])):
        g = np.array([x["acc"] - x["acc_best_member"] for x in S_])
        gs = np.array([x["acc_strict"] - x["acc_best_member_strict"] for x in S_])
        strength[nm] = {"n": len(S_), "share_above_best_member": float((g > 1e-9).mean()), "mean_gain": float(g.mean()),
                        "share_above_best_member_strict": float((gs > 1e-9).mean()), "mean_gain_strict": float(gs.mean())}
    rest = [m for m in range(M) if m not in top2]
    strength["acc_range_without_top2"] = [float(acc1[rest].min()), float(acc1[rest].max())]
    strength["all_but_top2"] = next({"acc": x["acc"], "acc_best_member": x["acc_best_member"]} for x in subsets if sorted(x["members"]) == sorted(rest))
    best = min(subsets, key=lambda x: x["nll_ess"])
    additions = {"per_judge": {t: {k_: int(v) for k_, v in d.items()} for t, d in add.items()}, "total": {k_: int(v) for k_, v in tot.items()},
                 "share_ess_worse": tot["ess_worse"] / tot["n"], "share_naive_worse": tot["naive_worse"] / tot["n"],
                 "best_subset": {"members": [tags[i] for i in best["members"]], "nll_ess": best["nll_ess"], "acc": best["acc"]},
                 "n_subsets_better_nll_than_full": int(sum(x["nll_ess"] < full["nll_ess"] for x in subsets if x["k"] < M)),
                 "n_subsets": len(subsets)}
    return {"subsets": subsets, "by_k": by_k, "law": law, "additions": additions, "strength": strength}


def hetero_block(X, V, s, group, rng, reps, folds, qid):
    """Critic vs blind-recomputation channels of the same M models, on the pairs where recomputation is defined."""
    M = X.shape[1]
    nc = group != "coding"
    Z, sn, qn = np.c_[X[nc], V[nc]], s[nc], qid[nc]
    R = within_label_corr(Z, sn)

    def blocks(R_):
        cc = [R_[i, j] for i in range(M) for j in range(i + 1, M)]
        rr = [R_[M + i, M + j] for i in range(M) for j in range(i + 1, M)]
        same = [R_[i, M + i] for i in range(M)]
        cross = [R_[i, M + j] for i in range(M) for j in range(M) if i != j]
        return np.mean(cc), np.mean(rr), np.mean(same), np.mean(cross)
    names = ("critic_critic", "recompute_recompute", "critic_recompute_same_model", "critic_recompute_cross_model")

    def summary(Zs, ss, qs):
        """Block means with question-cluster bootstrap intervals, and the paired contrasts between the blocks."""
        R_ = within_label_corr(Zs, ss)
        b0 = blocks(R_)
        bb = np.array([blocks(within_label_corr(Zs[bi], ss[bi])) for bi in cluster_boot(qs, 2000, rng)])
        d = lambda i, j: {"mean": float(b0[i] - b0[j]), "ci": ci(bb[:, i] - bb[:, j])}  # noqa: E731
        return {"n": int(len(ss)), "blocks": {nm: {"mean": float(v), "ci": ci(bb[:, i])} for i, (nm, v) in enumerate(zip(names, b0))},
                "diff_cc_minus_cross": d(0, 3), "diff_same_minus_cross": d(2, 3), "diff_cc_minus_rr": d(0, 1), "diff_same_minus_cc": d(2, 0)}
    out = {"R": R.round(4).tolist(), **summary(Z, sn, qn)}
    # the recomputation channel abstains on some pairs, and an abstention enters the correlation above as a score of zero;
    # the same comparison on the pairs on which every recomputation channel votes removes that effect
    Vn = V[nc]
    voted = (Vn != 0).all(1)
    wrong = sn[:, None] * X[nc] < 0
    out["matched"] = summary(Z[voted], sn[voted], qn[voted])
    out["coverage"] = {"vote_rate": [float((Vn[:, m] != 0).mean()) for m in range(M)], "all_vote": float(voted.mean()), "n_all_vote": int(voted.sum()),
                       "none_votes": int((Vn == 0).all(1).sum()),
                       "critic_error_when_solver_abstains": float(np.mean([wrong[Vn[:, m] == 0, m].mean() for m in range(M)])),
                       "critic_error_when_solver_votes": float(np.mean([wrong[Vn[:, m] != 0, m].mean() for m in range(M)]))}
    ev = SubsetEvaluator(Z, sn, reps, folds, rng, qn)

    def panel(cols):
        e = ev.evaluate(cols)
        pr = crossfit(Z[:, cols], sn, reps, folds, rng, qn)
        return {"k": len(cols), "n_eff": float(n_eff(R[np.ix_(cols, cols)])), "acc": e["acc"], "nll_naive": e["nll_naive_sum"],
                "nll_ess": e["nll_ess"], "nll_sum_ml": e["nll_sum_ml"],
                "acc_stacking": float(np.mean([acc_of(pr["stacking"][r], sn) for r in range(reps)])),
                "nll_stacking": float(np.mean([nll_of(pr["stacking"][r], sn) for r in range(reps)]))}

    def light(cols):
        e = ev.evaluate(cols)
        return {"k": len(cols), "n_eff": float(n_eff(R[np.ix_(cols, cols)])), "acc": e["acc"], "nll_ess": e["nll_ess"], "nll_sum_ml": e["nll_sum_ml"]}
    avg = lambda L: {k_: float(np.mean([x[k_] for x in L])) for k_ in L[0]}  # noqa: E731
    out["panels"] = {"critics": panel(list(range(M))), "recompute": panel(list(range(M, 2 * M))), "both": panel(list(range(2 * M)))}
    half = M // 2
    mixed, mixed_same, crit, rec = [], [], [], []
    for T in itertools.combinations(range(M), half):
        rest = [m for m in range(M) if m not in T]
        crit.append(light(list(T)))
        rec.append(light([M + m for m in T]))
        mixed_same.append(light(list(T) + [M + m for m in T]))
        if len(rest) == half:
            mixed.append(light(list(T) + [M + m for m in rest]))
    out["panels"]["half_critics"] = avg(crit)
    out["panels"]["half_recompute"] = avg(rec)
    out["panels"]["half_critics_plus_recompute_same_models"] = avg(mixed_same)
    if mixed:
        out["panels"]["half_critics_plus_recompute_other_models"] = avg(mixed)
    add = {"another_critic": [], "recompute_new_model": [], "recompute_panel_model": []}
    for m in range(M):
        base = [j for j in range(M) if j != m]
        b0 = light(base)
        for nm, extra in (("another_critic", [m]), ("recompute_new_model", [M + m]), ("recompute_panel_model", [M + base[0]])):
            e = light(base + extra)
            add[nm].append({"d_n_eff": e["n_eff"] - b0["n_eff"], "d_acc": e["acc"] - b0["acc"], "d_nll": e["nll_sum_ml"] - b0["nll_sum_ml"]})
    out["add_one"] = {nm: avg(v) for nm, v in add.items()}
    return out


def conformal_block(X, s, rng, qid, splits=300):
    n = len(s)
    out = {}
    for alpha in (0.10, 0.05):
        cov, size = [], []
        for _ in range(splits):
            perm = grouped_perm(qid, rng)
            c1, c2 = cut(perm, qid, int(0.4 * n)), cut(perm, qid, int(0.7 * n))
            fit, cal, te = perm[:c1], perm[c1:c2], perm[c2:]
            o_cal, _ = aggregate(X[fit], s[fit], X[cal])
            o_te, _ = aggregate(X[fit], s[fit], X[te])
            sc = np.sort(1 - expit(s[cal] * o_cal["ess"]))
            rank = int(np.ceil((len(cal) + 1) * (1 - alpha)))      # the cutoff is the rank-th smallest calibration score
            qhat = sc[rank - 1] if rank <= len(cal) else np.inf    # (np.quantile(..., method="higher") at rank/n returns the next one)
            p_true = expit(s[te] * o_te["ess"])
            in_true, in_false = (1 - p_true) <= qhat, p_true <= qhat
            cov.append(in_true.mean())
            size.append((in_true.astype(int) + in_false.astype(int)).mean())
        out[str(alpha)] = {"coverage": float(np.mean(cov)), "coverage_sd": float(np.std(cov)), "set_size": float(np.mean(size)), "n_cal": int(len(cal)), "rank": rank}
    return out


def selection_block(X, s, qid, cost1, seed, reps, folds, budget=None):
    """A panel chosen by a rule that could be used in practice, scored on questions that played no part in the choice.
    On the training questions of each outer fold, every non-empty subset of the judges is scored by inner cross-fitting
    (Platt slopes fitted on the inner training folds, equal-weight sum, a tie counts as half correct); the most accurate
    subset is selected, the cheaper one in case of a tie, and applied to the outer test fold with slopes refitted on all
    training questions. budget: only subsets whose list price is at most this value are eligible."""
    n, M = X.shape
    sub = np.array([[(b >> j) & 1 for j in range(M)] for b in range(1, 2 ** M)], float)
    sub_cost = sub @ cost1
    ok = np.ones(len(sub), bool) if budget is None else sub_cost <= budget
    half = lambda L, sv: np.where(L * sv[:, None] > 0, 1.0, np.where(L == 0, 0.5, 0.0))  # noqa: E731
    strict = lambda L, sv: (L * sv > 0).astype(float)                                     # noqa: E731
    slopes = lambda rows: np.array([platt(s[rows] * X[rows, m]) for m in range(M)])       # noqa: E731
    top = int(np.argmax([acc_of(X[:, m], s) for m in range(M)]))
    outer = np.random.default_rng(seed)
    c_sel, c_fix, cost_sel = np.zeros((reps, n)), np.zeros((reps, n)), np.zeros((reps, n))
    l_sel, l_fix = np.zeros((reps, n)), np.zeros((reps, n))
    cs_sel, cs_fix = np.zeros((reps, n)), np.zeros((reps, n))
    sizes, with_top, picks = [], [], {}
    for r in range(reps):
        fo = fold_ids(qid, folds, outer)
        for f in range(folds):
            te, tr = np.flatnonzero(fo == f), np.flatnonzero(fo != f)
            fi = fold_ids(qid[tr], folds, np.random.default_rng(list(seed) + [r, f]))
            score = np.zeros(len(sub))
            for j in range(folds):
                itr, ite = tr[fi != j], tr[fi == j]
                score += half((X[ite] * slopes(itr)) @ sub.T, s[ite]).sum(0)
            score[~ok] = -1.0
            best = np.flatnonzero(score >= score.max() - 1e-9)
            pick = int(best[np.argmin(sub_cost[best])])
            a = slopes(tr)
            c_sel[r, te] = half(((X[te] * a) @ sub[pick])[:, None], s[te])[:, 0]
            c_fix[r, te] = half((X[te, top] * a[top])[:, None], s[te])[:, 0]
            cs_sel[r, te], cs_fix[r, te] = strict((X[te] * a) @ sub[pick], s[te]), strict(X[te, top] * a[top], s[te])
            T = np.flatnonzero(sub[pick])
            ne = n_eff(corr_from_cov(np.cov((X[tr] * a * s[tr][:, None])[:, T], rowvar=False))) if len(T) > 1 else 1.0
            l_sel[r, te] = -log_expit(s[te] * (ne / len(T)) * ((X[te] * a) @ sub[pick]))      # Eq. (2) on the selected panel
            l_fix[r, te] = -log_expit(s[te] * X[te, top] * a[top])
            cost_sel[r, te] = sub_cost[pick]
            sizes.append(float(sub[pick].sum()))
            with_top.append(bool(sub[pick, top]))
            picks[pick] = picks.get(pick, 0) + 1
    d, ds, dl = (c_sel - c_fix).mean(0), (cs_sel - cs_fix).mean(0), (l_sel - l_fix).mean(0)
    rng = np.random.default_rng(list(seed) + [999])
    bidx = cluster_boot(qid, 2000, rng)
    bd, bds, bdl = ([v[bi].mean() for bi in bidx] for v in (d, ds, dl))
    common = max(picks, key=picks.get)
    return {"reps": reps, "folds": folds, "n_subsets": int(ok.sum()), "budget": budget, "acc_selected": float(c_sel.mean()), "acc_fixed": float(c_fix.mean()),
            "acc_selected_by_rep": [float(v) for v in c_sel.mean(1)], "diff": {"mean": float(d.mean()), "ci": ci(bd)},
            "nll_selected": float(l_sel.mean()), "nll_fixed": float(l_fix.mean()), "nll_diff": {"mean": float(dl.mean()), "ci": ci(bdl)},
            "acc_selected_strict": float(cs_sel.mean()), "acc_fixed_strict": float(cs_fix.mean()), "diff_strict": {"mean": float(ds.mean()), "ci": ci(bds)},
            "cost_selected": float(cost_sel.mean()), "cost_fixed": float(cost1[top]), "mean_size": float(np.mean(sizes)),
            "share_folds_with_top_judge": float(np.mean(with_top)), "n_distinct_panels": len(picks),
            "most_frequent_panel": {"members": [int(j) for j in np.flatnonzero(sub[common])], "folds": int(picks[common])},
            "share_reps_selected_better": float(np.mean(c_sel.mean(1) > c_fix.mean(1) + 1e-12))}


def domain_block(X, s, group, top):
    """Fit on three question sources, test on the fourth (no random folds: one split per source)."""
    out = {}
    for g in sorted(set(group)):
        te = group == g
        o, info = aggregate(X[~te], s[~te], X[te], fixed=top)
        out[g] = {"n": int(te.sum()), "selected_judge": int(info["best"]),
                  **{nm: {"nll": nll_of(o[nm], s[te]), "acc": acc_of(o[nm], s[te])} for nm in ("naive_sum", "ess", "sum_ml", "stacking", "best_single", "fixed_single")}}
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    def stream(i):
        """An independent, reproducible random stream per analysis block, so that changing one block leaves the others unchanged."""
        return np.random.default_rng([SEED, i])
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "prices.json")) as f:
        prices = json.load(f)

    items = load_items(a.data)
    n = len(items)
    P, V, solved, tok, src, reparsed, truncated, P_run, provisional = load_panel(items, a.raw, ALL)
    qid = np.array([it["qid"] for it in items])
    H = np.array([it["label"] == "A>B" for it in items], int)
    s = 2 * H - 1
    group = np.array([it["group"] for it in items])
    q = np.clip(P / 100.0, 1 / 21, 20 / 21)
    lg = logit(q)                                                            # NaN where a call is missing or unparsed
    x_ab, x_ba = np.nan_to_num(lg[:, :, 0]).T, -np.nan_to_num(lg[:, :, 1]).T   # (n, 12) evidence for A in each order
    X = (x_ab + x_ba) / 2                                                    # order-averaged critic scores
    Vt = V.T
    missing = np.isnan(P)
    col = {t: i for i, t in enumerate(ALL)}
    fl, sm = [col[t] for t in MAIN], [col[t] for t in SECOND]
    q_mult = np.bincount(np.bincount(qid))
    res = {"n_pairs": n, "main": MAIN, "second": SECOND, "label_A_share": float(H.mean()),
           "groups": {g: int((group == g).sum()) for g in sorted(set(group))},
           "questions": {"n": int(qid.max() + 1), "with_one_pair": int(q_mult[1]), "with_two_pairs": int(q_mult[2]), "max_pairs": int(len(q_mult) - 1),
                         "two_pairs_in_both_splits": int(sum(len({items[i]["split"] for i in np.flatnonzero(qid == q)}) == 2 for q in np.flatnonzero(np.bincount(qid) == 2)))},
           "parser_audit": {"n_final_judgments": int(reparsed.size), "n_reparsed": int(reparsed.sum()), "n_reparsed_truncated": int((reparsed & truncated).sum()),
                            "n_reparsed_now_missing": int((reparsed & np.isnan(P)).sum()),
                            "n_not_a_verdict": int((reparsed & ~provisional).sum()), "n_provisional": int(provisional.sum()),
                            "by_judge": {t: int(reparsed[i].sum()) for i, t in enumerate(ALL) if reparsed[i].any()}}}
    fmt3 = np.array([answer_format(it["question"]) == "int3" for it in items])
    res["three_digit"] = {"n_pairs": int(fmt3.sum()), "votes": int((V[:, fmt3] != 0).sum()), "votes_main": int((V[:len(MAIN)][:, fmt3] != 0).sum()),
                          "votes_agree_with_label": int(((V[:, fmt3] * s[fmt3]) > 0).sum()), "channels": int(V[:, fmt3].size)}
    print(f"   questions: {res['questions']};  judgments re-parsed to a different value: {res['parser_audit']['n_reparsed']} of {reparsed.size} {res['parser_audit']['by_judge']}")
    print(f"   three-digit questions: {res['three_digit']}")

    # ---- 1. individual judges ---------------------------------------------------------------------
    print(f"\n1. Individual judges (n = {n} pairs)")
    print(f"{'judge':<19}{'acc':>6}{'AUROC':>7}{'1-ord':>7}{'swap':>6}{'P1st':>6}{'tie':>6}{'miss':>6}{'slope':>6} |{'rec acc':>8}{'votes':>6} |{'tok/verdict':>12}{'$/1k verd':>10}{'$/1k solve':>11}")
    judges = {}
    for t in ALL:
        m = col[t]
        xm, sa, sb = X[:, m], x_ab[:, m], x_ba[:, m]
        ok = ~missing[m].any(1) & (sa != 0) & (sb != 0)
        pv = P[m][~missing[m]]
        v = Vt[:, m]
        voted = v != 0
        pr = prices[t]
        c_in, c_out, s_in, s_out = (tok[t][k] for k in ("critic_in", "critic_out", "solve_in", "solve_out"))
        n_solve = max(int(solved[m].sum()), 1)
        judges[t] = j = {
            "vendor": pr["vendor"], "model_id": pr["model_id"], "tier": "main" if t in MAIN else "second",
            "acc": acc_of(xm, s), "acc_strict": acc_strict(xm, s), "auroc": auroc(xm, s),
            "share_retry": float(((src[m] == 2) & ~missing[m]).mean()), "share_repair": float(((src[m] == 3) & ~missing[m]).mean()),
            "acc_single_order": float(np.r_[np.where(sa == 0, 0.5, s * sa > 0), np.where(sb == 0, 0.5, s * sb > 0)].mean()),
            "swap_consistency": float(((np.sign(sa) == np.sign(sb)) & ok).mean()),
            "first_pref": float((pv > 50).sum() / max((pv != 50).sum(), 1)), "tie_rate": float((xm == 0).mean()),
            "missing_rate": float(missing[m].mean()), "platt_slope": platt(s * xm),
            "rec_acc_when_voting": float((s[voted] * v[voted] > 0).mean()) if voted.any() else float("nan"),
            "rec_vote_rate": float(voted.mean()), "rec_vote_rate_noncoding": float(voted[group != "coding"].mean()),
            "rec_platt_slope": platt(s * v),
            "tok_per_verdict": (c_in + c_out) / n, "tok_in_per_verdict": c_in / n, "tok_out_per_verdict": c_out / n,
            "usd_per_1k_verdicts": 1000 * (c_in * pr["in"] + c_out * pr["out"]) / 1e6 / n,
            "tok_per_solve": (s_in + s_out) / n_solve, "usd_per_1k_solves": 1000 * (s_in * pr["in"] + s_out * pr["out"]) / 1e6 / n_solve,
            "usd_total": (c_in * pr["in"] + c_out * pr["out"] + s_in * pr["in"] + s_out * pr["out"]) / 1e6,
            "critic_calls": int((~missing[m]).sum()), "solve_calls": int(solved[m].sum()), "retries": int(tok[t]["retries"]), "repairs": int(tok[t]["repairs"]),
            "cache_read_share": tok[t]["cache_read"] / max(c_in, 1), "cache_write_share": tok[t]["cache_write"] / max(c_in, 1)}
        print(f"{t:<19}{j['acc']:>6.3f}{j['auroc']:>7.3f}{j['acc_single_order']:>7.3f}{j['swap_consistency']:>6.2f}{j['first_pref']:>6.2f}{j['tie_rate']:>6.2f}"
              f"{j['missing_rate']:>6.3f}{j['platt_slope']:>6.2f} |{j['rec_acc_when_voting']:>8.3f}{j['rec_vote_rate']:>6.2f} |{j['tok_per_verdict']:>12.0f}"
              f"{j['usd_per_1k_verdicts']:>10.2f}{j['usd_per_1k_solves']:>11.2f}")
    res["judges"] = judges
    res["spend_usd_total"] = float(sum(j["usd_total"] for j in judges.values()))
    print(f"   list-price cost of all calls: ${res['spend_usd_total']:.0f}")
    acc_all = np.array([judges[t]["acc"] for t in ALL])

    # ---- 2. main panel: correlation and effective size --------------------------------------------
    Xf = X[:, fl]
    res["corr"] = c = corr_block(Xf, s, group, stream(1), MAIN, qid)
    Rw_ = np.array(c["R_within"])
    iu = np.triu_indices(len(fl), 1)
    order_ = np.argsort(-Rw_[iu])
    c["second_pair"] = [MAIN[int(iu[0][order_[1]])], MAIN[int(iu[1][order_[1]])], float(Rw_[iu][order_[1]])]
    # single-order judgments by the call that produced them (all twelve judges)
    ev_single = (P - 50.0) * np.array([1.0, -1.0]) * s[None, :, None]
    okj = ~np.isnan(P)
    res["calls"] = {nm: {"n": int((okj & (src == k_)).sum()), "share": float((okj & (src == k_)).sum() / okj.sum()),
                         "acc": float(np.where(ev_single == 0, 0.5, ev_single > 0)[okj & (src == k_)].mean())} for k_, nm in ((1, "first"), (2, "retry"), (3, "repair"))}
    print(f"   single-order judgments by call: {res['calls']}")
    lg_run = logit(np.clip(P_run / 100.0, 1 / 21, 20 / 21))                # the same scores with the probabilities as parsed at run time
    X_run = (np.nan_to_num(lg_run[:, :, 0]).T - np.nan_to_num(lg_run[:, :, 1]).T) / 2
    d_acc = np.array([acc_of(X[:, m], s) - acc_of(X_run[:, m], s) for m in range(len(ALL))])
    res["parser_audit"].update({"n_eff_main_run_time_parser": float(n_eff(within_label_corr(X_run[:, fl], s))), "n_eff_main": c["n_eff"],
                                "largest_accuracy_change": {"judge": ALL[int(np.argmax(np.abs(d_acc)))], "points": float(100 * d_acc[np.argmax(np.abs(d_acc))])},
                                "entries_changed": int((np.abs(X - X_run) > 1e-12).sum())})
    print(f"   effect of the parser correction: N_eff {res['parser_audit']['n_eff_main_run_time_parser']:.4f} -> {c['n_eff']:.4f}; largest change in a judge's accuracy: {res['parser_audit']['largest_accuracy_change']}")
    print(f"\n2. Main panel (k = {len(fl)}): within-label mean rho = {c['rho_within']:.3f} {c['rho_within_ci']}, range [{c['rho_min']:.2f}, {c['rho_max']:.2f}]")
    print(f"   N_eff = {c['n_eff']:.2f} {c['n_eff_ci']}   |   label ignored: rho = {c['rho_mixture']:.3f}, N_eff = {c['n_eff_mixture']:.2f} {c['n_eff_mixture_ci']}")
    for m, t in enumerate(MAIN):
        print(f"   {t:<19}" + " ".join(f"{c['R_within'][m][j]:5.2f}" for j in range(len(fl))))
    for g, v in c["by_group"].items():
        print(f"   group {g:<10} n={v['n']:>3}  rho={v['rho_within']:.3f}  N_eff={v['n_eff']:.2f}")
    print("   precision of N_eff against the number of labeled pairs (500 subsamples): "
          + "; ".join(f"n={r['n']}: {r['n_eff_mean']:.2f} +- {r['n_eff_sd']:.2f}" for r in c["precision"]) + f";  most correlated pair: {c['max_pair']}")
    # robustness: the same quantities from hard votes (correct / tie / wrong) instead of graded scores
    votes = np.sign(Xf) * s[:, None]
    Rv = corr_from_cov(np.cov(votes, rowvar=False))
    wrong = (votes < 0)
    n_wrong = wrong.sum(1)
    top2 = np.argsort(-acc_all[fl])[:2]
    res["robust"] = {"rho_hard_votes": mean_offdiag(Rv), "n_eff_hard_votes": float(n_eff(Rv)),
                     "pairs_all_wrong": int((n_wrong == len(fl)).sum()), "pairs_ge7_wrong": int((n_wrong >= len(fl) - 1).sum()),
                     "pairs_ge_half_wrong": int((n_wrong >= len(fl) / 2).sum()), "pairs_none_wrong": int((n_wrong == 0).sum()),
                     "top2": [MAIN[i] for i in top2], "top2_both_wrong": int((wrong[:, top2[0]] & wrong[:, top2[1]]).sum()),
                     "top2_wrong_each": [int(wrong[:, i].sum()) for i in top2],
                     "top2_expected_both_wrong_if_independent": float(wrong[:, top2[0]].mean() * wrong[:, top2[1]].mean() * n)}
    keep = n_wrong < len(fl) - 1                     # sensitivity: without the pairs on which at least seven of the eight judges are wrong
    R_keep = within_label_corr(Xf[keep], s[keep])
    res["robust"].update({"pairs_dropped": int((~keep).sum()), "rho_without_ge7_wrong": mean_offdiag(R_keep), "n_eff_without_ge7_wrong": float(n_eff(R_keep))})
    hard = []                                        # the pairs on which at least seven of the eight judges disagree with the released label
    for i in np.flatnonzero(~keep):
        it = items[i]
        fmt = answer_format(it["question"])
        ea, eb = extract(it["response_A"], fmt), extract(it["response_B"], fmt)
        hard.append({"pair_id": it["pair_id"], "source": it["source"], "group": it["group"], "label": it["label"], "n_wrong": int(n_wrong[i]),
                     "same_extracted_answer": bool(ea is not None and ea == eb)})
    res["robust"]["ge7_wrong_pairs"] = hard
    res["robust"]["ge7_same_answer"] = int(sum(h_["same_extracted_answer"] for h_ in hard))
    res["robust"]["ge7_by_group"] = {g: int(sum(h_["group"] == g for h_ in hard)) for g in sorted({h_["group"] for h_ in hard})}
    # sensitivity of the pooling comparison: the same cross-fitting without these pairs
    top_main = int(np.argmax(acc_all[fl]))
    pk = crossfit(Xf[keep], s[keep], a.reps, a.folds, stream(13), qid[keep], fixed=top_main)
    res["robust"]["without_ge7"] = {nm: {"acc": float(np.mean([acc_of(pk[nm][r_], s[keep]) for r_ in range(a.reps)])),
                                         "nll": float(np.mean([nll_of(pk[nm][r_], s[keep]) for r_ in range(a.reps)])),
                                         "slope": float(np.mean([platt(s[keep] * pk[nm][r_], ridge=1e-6) for r_ in range(a.reps)]))}
                                    for nm in ("fixed_single", "best_single", "naive_sum", "ess", "sum_ml", "stacking")}
    b14 = cluster_boot(qid[keep], 2000, stream(14))          # paired NLL differences of the same run, single judge minus pooling rule

    def paired_kept(x_, y_):
        d_ = (-log_expit(s[keep] * pk[x_]) + log_expit(s[keep] * pk[y_])).mean(0)
        return {"mean": float(d_.mean()), "ci": ci(np.array([d_[bi].mean() for bi in b14]))}
    res["robust"]["without_ge7_paired"] = {f"{x_}_minus_{y_}": paired_kept(x_, y_) for x_ in ("fixed_single", "best_single") for y_ in ("ess", "stacking")}
    rb = res["robust"]
    print(f"   hard votes: rho = {rb['rho_hard_votes']:.3f}, N_eff = {rb['n_eff_hard_votes']:.2f};  pairs with all {len(fl)} judges wrong: {rb['pairs_all_wrong']}, "
          f">= {len(fl) - 1} wrong: {rb['pairs_ge7_wrong']}, no judge wrong: {rb['pairs_none_wrong']}")
    print(f"   without the {rb['pairs_dropped']} pairs on which >= {len(fl) - 1} judges are wrong: rho = {rb['rho_without_ge7_wrong']:.3f}, N_eff = {rb['n_eff_without_ge7_wrong']:.2f}")
    print(f"   two strongest ({rb['top2']}): wrong on {rb['top2_wrong_each']} pairs, both wrong on {rb['top2_both_wrong']} "
          f"(expected {rb['top2_expected_both_wrong_if_independent']:.1f} if independent)")

    # ---- 3. main panel: aggregators -----------------------------------------------------------------
    res["agg"] = ag = aggregator_block(Xf, s, stream(2), a.reps, a.folds, qid)
    order = ["fixed_single", "best_acc_single", "best_single", "majority", "mean", "naive_sum", "ess", "ess_softcap", "ess_sw", "ess_cov", "sum_ml", "stacking", "gauss_bayes"]
    print(f"\n3. Aggregators on the main panel ({a.reps} x {a.folds}-fold cross-fitting; held-out metrics)")
    print(f"{'aggregator':<14}{'acc':>7}{'95% CI':>16}{'NLL':>7}{'95% CI':>16}{'Brier':>7}{'ECE':>7}{'slope':>7}{'max loss':>9}")
    for name in order:
        m_ = ag["summary"][name]
        print(f"{name:<14}{m_['acc']:>7.3f}  [{m_['acc_ci'][0]:.3f},{m_['acc_ci'][1]:.3f}]{m_['nll']:>7.3f}  [{m_['nll_ci'][0]:.3f},{m_['nll_ci'][1]:.3f}]"
              f"{m_['brier']:>7.3f}{m_['ece']:>7.3f}{m_['slope']:>7.2f}{m_['max_loss']:>9.1f}")
    for k_, v_ in ag["paired"].items():
        print(f"   {k_:<36} {v_['mean']:+.4f}  95% CI [{v_['ci'][0]:+.4f}, {v_['ci'][1]:+.4f}]")
    ag["selected_judge"] = {nm: {"share": {t: sh[i] for i, t in enumerate(MAIN)},
                                 "usd_per_1k": float(sum(sh[i] * judges[t]["usd_per_1k_verdicts"] for i, t in enumerate(MAIN)))}
                            for nm, sh in ag.pop("selected_share").items()}
    st_ = ag.pop("selected_ties")
    ag["selected_judge"]["best_acc_single"].update({"folds": st_["folds"], "folds_with_tie": st_["folds_with_tie"], "tied_judges": [MAIN[i] for i in st_["tied_judges"]]})
    print(f"   folds in which two judges share the highest calibration accuracy: {st_['folds_with_tie']} of {st_['folds']} ({', '.join(MAIN[i] for i in st_['tied_judges'])})")
    for nm, v_ in ag["selected_judge"].items():
        print(f"   {nm}: mean price ${v_['usd_per_1k']:.2f} per 1,000 verdicts; share of held-out pairs: "
              + ", ".join(f"{t} {x:.2f}" for t, x in v_["share"].items() if x > 0))
    tj = ag["top_judge"]
    print(f"   most accurate judge alone: {MAIN[tj['index']]}  accuracy {tj['acc']:.3f} (ties half), {tj['acc_strict']:.3f} (ties as errors), tie rate {tj['tie_rate']:.3f}")
    sf = ag["scale_factors"]
    print(f"   scale on the pooled sum:  N_eff/k = {sf['c_corr']:.3f} {sf['c_corr_ci']}   strength-weighted = {sf['c_sw']:.3f} {sf['c_sw_ci']} "
          f"(kappa {sf['kappa']:.3f} {sf['kappa_ci']})   raw second moments = {sf['c_cov']:.3f}   maximum likelihood = {sf['c_ml']:.3f} {sf['c_ml_ci']}")
    print(f"   (N_eff/k) / (ML scale): bootstrap interval {sf['ratio_corr_over_ml_ci']};  var/mean of the calibrated channels: "
          + " ".join(f"{v:.2f}" for v in sf["var_over_mean"]) + "  (2 for a Gaussian log-LR)")
    print("   held-out NLL vs number of calibration labels:")
    names = ("naive_sum", "ess", "ess_sw", "sum_ml", "stacking", "gauss_bayes", "best_single")
    print(f"   {'n_cal':>6}" + "".join(f"{nm:>13}" for nm in names))
    for row in ag["label_efficiency"]:
        print(f"   {row['n_cal']:>6}" + "".join(f"{row[nm]:>13.3f}" for nm in names))

    # ---- 4. main panel: size ----------------------------------------------------------------------
    res["size"] = sz = subset_block(Xf, s, acc_all[fl], stream(3), a.reps, a.folds, MAIN, qid)
    print("\n4. Panel size: all subsets of the main-panel judges")
    print(f"{'k':>3}{'sets':>6}{'acc':>7}{'min':>7}{'max':>7}{'best mem':>9}{'beats':>7}{'below':>7}{'N_eff':>7}{'law':>7}{'law sw':>7}{'indep':>7}{'NLL naive':>10}{'NLL ESS':>9}{'NLL ML':>8}{'ECE naive':>10}{'ECE ESS':>8}")
    for r in sz["by_k"]:
        print(f"{r['k']:>3}{r['n_subsets']:>6}{r['acc_mean']:>7.3f}{r['acc_min']:>7.3f}{r['acc_max']:>7.3f}{r['acc_best_member_mean']:>9.3f}{r['share_beating_best_member']:>7.2f}"
              f"{r['share_below_best_member']:>7.2f}{r['n_eff_mean']:>7.2f}{r['acc_pred_neff_mean']:>7.3f}{r['acc_pred_sw_mean']:>7.3f}{r['acc_pred_indep_mean']:>7.3f}"
              f"{r['nll_naive_mean']:>10.3f}{r['nll_ess_mean']:>9.3f}{r['nll_sum_ml_mean']:>8.3f}{r['ece_naive_mean']:>10.3f}{r['ece_ess_mean']:>8.3f}")
    lw = sz["law"]
    ad = sz["additions"]
    print(f"   baseline 'panel = best member': mean abs. error {lw['best_member_mae']:.4f};  full panel: Eq.(4) predicts {lw['full_pred']:.3f}, observed {lw['full_obs']:.3f}")
    print(f"   in units of a member of r.m.s. strength (accuracy {lw['acc_rms_member']:.3f}): most accurate judge = {lw['units_top_judge']:.2f}, pooled panel = {lw['units_pooled_panel']:.2f}")
    print(f"   one more judge: Eq.(2) NLL gets worse in {ad['total']['ess_worse']} of {ad['total']['n']} single additions ({ad['share_ess_worse']:.0%}); naive NLL in {ad['share_naive_worse']:.0%}")
    print("      per added judge (Eq.2 NLL worse / additions): " + ", ".join(f"{t} {v['ess_worse']}/{v['n']}" for t, v in ad["per_judge"].items()))
    print(f"      best sub-panel by Eq.(2) NLL: {ad['best_subset']}; sub-panels with lower NLL than the full panel: {ad['n_subsets_better_nll_than_full']} of {ad['n_subsets'] - 1}")
    print("      share of sub-panels more accurate than their best member, ties as errors: " + " ".join(f"k={r['k']}:{r['share_beating_best_member_strict']:.2f}" for r in sz["by_k"]))
    print(f"   predicting subset accuracy (k>=2): mean abs. error  Eq.(4) {lw['acc_pred_neff_mae']:.4f} (bias {lw['acc_pred_neff_bias']:+.4f}), "
          f"strength-weighted {lw['acc_pred_sw_mae']:.4f} (bias {lw['acc_pred_sw_bias']:+.4f}), independence {lw['acc_pred_indep_mae']:.4f} (bias {lw['acc_pred_indep_bias']:+.4f})")

    # ---- 5. order effects -----------------------------------------------------------------------------
    a_full = np.array([platt(s * X[:, m]) for m in fl])
    Lab, Lba = (x_ab[:, fl] * a_full).sum(1), (x_ba[:, fl] * a_full).sum(1)
    jf = [judges[t] for t in MAIN]
    res["order"] = o = {"panel_swap_consistency_no_averaging": float((np.sign(Lab) == np.sign(Lba)).mean()),
                        "panel_acc_AB_only": acc_of(Lab, s), "panel_acc_BA_only": acc_of(Lba, s), "panel_acc_order_averaged": acc_of(Lab + Lba, s),
                        "judge_swap_min": min(j["swap_consistency"] for j in jf), "judge_swap_max": max(j["swap_consistency"] for j in jf),
                        "judge_swap_mean": float(np.mean([j["swap_consistency"] for j in jf])),
                        "judge_first_pref_min": min(j["first_pref"] for j in jf), "judge_first_pref_max": max(j["first_pref"] for j in jf),
                        "judge_gain_from_averaging_mean": float(np.mean([j["acc"] - j["acc_single_order"] for j in jf])),
                        "all_swap_min": min(j["swap_consistency"] for j in judges.values()),
                        "all_first_pref_min": min(j["first_pref"] for j in judges.values()),
                        "all_first_pref_max": max(j["first_pref"] for j in judges.values())}
    print(f"\n5. Order effects (main panel): judge swap consistency {o['judge_swap_min']:.2f}-{o['judge_swap_max']:.2f} (mean {o['judge_swap_mean']:.2f}); "
          f"first-position preference {o['judge_first_pref_min']:.2f}-{o['judge_first_pref_max']:.2f}; mean accuracy gain from averaging "
          f"{o['judge_gain_from_averaging_mean']:+.3f}; panel AB-only vs BA-only verdicts agree on {o['panel_swap_consistency_no_averaging']:.3f}")

    # ---- 6. critic vs recomputation (main-panel models) ------------------------------------------------
    res["hetero"] = h = hetero_block(Xf, Vt[:, fl], s, group, stream(4), 4, a.folds, qid)
    print(f"\n6. Critic vs blind recomputation, main-panel models, {h['n']} non-coding pairs: mean within-label correlation")
    for nm, b_ in h["blocks"].items():
        print(f"   {nm:<30}{b_['mean']:>7.3f}  {b_['ci']}")
    for nm in ("diff_cc_minus_cross", "diff_same_minus_cross", "diff_cc_minus_rr", "diff_same_minus_cc"):
        print(f"   {nm:<30}{h[nm]['mean']:>+7.3f}  {h[nm]['ci']}")
    hm, hc = h["matched"], h["coverage"]
    print(f"   recomputation vote rate {min(hc['vote_rate']):.2f}-{max(hc['vote_rate']):.2f}; all {len(fl)} channels vote on {hc['n_all_vote']} pairs ({hc['all_vote']:.0%}); "
          f"critic error rate where its solver abstains / votes: {hc['critic_error_when_solver_abstains']:.3f} / {hc['critic_error_when_solver_votes']:.3f}")
    print(f"   on those {hm['n']} pairs: " + ", ".join(f"{nm} {b_['mean']:.3f} {b_['ci']}" for nm, b_ in hm["blocks"].items()))
    for nm in ("diff_cc_minus_cross", "diff_same_minus_cross", "diff_same_minus_cc"):
        print(f"   matched {nm:<22}{hm[nm]['mean']:>+7.3f}  {hm[nm]['ci']}")
    for nm, v in h["panels"].items():
        print(f"   {nm:<42} k={v['k']:>3.0f} N_eff={v['n_eff']:.2f} acc={v['acc']:.3f} NLL(Eq.2)={v['nll_ess']:.3f} NLL(ML)={v['nll_sum_ml']:.3f}"
              + (f" stacking acc={v['acc_stacking']:.3f} NLL={v['nll_stacking']:.3f}" if "acc_stacking" in v else ""))
    for nm, v in h["add_one"].items():
        print(f"   add to a {len(fl) - 1}-critic panel: {nm:<24} dN_eff {v['d_n_eff']:+.2f}  d acc {v['d_acc']:+.4f}  d NLL {v['d_nll']:+.4f}")

    # ---- 7. conformal sets --------------------------------------------------------------------------
    res["conformal"] = cf = conformal_block(Xf, s, stream(5), qid)
    for al, v in cf.items():
        print(f"\n7. Split-conformal label sets (main panel, Eq. 2 posterior), alpha = {al}: coverage {v['coverage']:.3f} "
              f"(s.d. {v['coverage_sd']:.3f}), mean set size {v['set_size']:.2f}")

    # ---- 8. small panel and the union --------------------------------------------------------------
    res["second_corr"] = corr_block(X[:, sm], s, group, stream(6), SECOND, qid, boot=1000)
    res["second_agg"] = aggregator_block(X[:, sm], s, stream(7), a.reps, a.folds, qid, boot=2000)
    res["all_corr"] = corr_block(X, s, group, stream(8), ALL, qid, boot=1000)
    res["all_agg"] = aggregator_block(X, s, stream(9), a.reps, a.folds, qid, boot=2000)
    print("\n8. Panels compared")
    print(f"{'panel':<10}{'k':>3}{'rho':>7}{'N_eff':>7}{'best acc':>9}{'pooled acc':>11}{'stack acc':>10}{'NLL naive':>10}{'NLL ESS':>9}{'NLL stack':>10}{'NLL best':>9}")
    for nm, cc, aa, k_ in (("main", res["corr"], res["agg"], len(fl)), ("second", res["second_corr"], res["second_agg"], len(sm)), ("all", res["all_corr"], res["all_agg"], len(ALL))):
        su = aa["summary"]
        print(f"{nm:<10}{k_:>3}{cc['rho_within']:>7.3f}{cc['n_eff']:>7.2f}{su['best_single']['acc']:>9.3f}{su['naive_sum']['acc']:>11.3f}{su['stacking']['acc']:>10.3f}"
              f"{su['naive_sum']['nll']:>10.3f}{su['ess']['nll']:>9.3f}{su['stacking']['nll']:>10.3f}{su['best_single']['nll']:>9.3f}")

    # ---- 9. vendor and tier structure over all 13 judges ----------------------------------------------
    R13 = np.array(res["all_corr"]["R_within"])
    vend = [prices[t]["vendor"] for t in ALL]
    tier = ["M" if t in MAIN else "S" for t in ALL]
    pairs = [(i, j) for i in range(len(ALL)) for j in range(i + 1, len(ALL))]
    kinds = {"main_main": [p for p in pairs if tier[p[0]] == tier[p[1]] == "M"],
             "second_second": [p for p in pairs if tier[p[0]] == tier[p[1]] == "S"],
             "cross_tier_same_vendor": [p for p in pairs if tier[p[0]] != tier[p[1]] and vend[p[0]] == vend[p[1]]],
             "cross_tier_other_vendor": [p for p in pairs if tier[p[0]] != tier[p[1]] and vend[p[0]] != vend[p[1]]]}
    bidx10 = cluster_boot(qid, 2000, stream(10))
    bR = [within_label_corr(X[bi], s[bi]) for bi in bidx10]
    mean_of = lambda R_, ps: float(np.mean([R_[i, j] for i, j in ps]))  # noqa: E731
    res["vendor"] = {k_: {"n_pairs": len(ps), "mean": mean_of(R13, ps), "ci": ci([mean_of(r_, ps) for r_ in bR]),
                          "pairs": [[ALL[i], ALL[j], float(R13[i, j])] for i, j in ps] if len(ps) <= 3 else None} for k_, ps in kinds.items()}
    dv = [mean_of(r_, kinds["cross_tier_same_vendor"]) - mean_of(r_, kinds["cross_tier_other_vendor"]) for r_ in bR]
    res["vendor"]["same_minus_other_vendor"] = {"mean": mean_of(R13, kinds["cross_tier_same_vendor"]) - mean_of(R13, kinds["cross_tier_other_vendor"]), "ci": ci(dv)}
    # how much of the pair correlation is explained by the accuracy of the weaker member, and how much by a shared vendor
    def pair_regression(R_, acc_):
        y = np.array([R_[i, j] for i, j in pairs])
        weaker = np.array([min(acc_[i], acc_[j]) for i, j in pairs])
        same = np.array([float(vend[i] == vend[j]) for i, j in pairs])
        r2 = lambda x: float(np.corrcoef(x, y)[0, 1] ** 2)  # noqa: E731
        A = np.c_[np.ones(len(y)), weaker, same]
        beta = np.linalg.lstsq(A, y, rcond=None)[0]
        resid = y - A @ beta
        return r2(weaker), r2(same), float(beta[2]), float(beta[1]), float(1 - resid.var() / y.var())
    reg = pair_regression(R13, acc_all)
    breg = np.array([pair_regression(r_, np.array([acc_of(X[bi][:, m_], s[bi]) for m_ in range(len(ALL))])) for r_, bi in zip(bR[:1000], bidx10[:1000])])
    res["vendor"]["regression"] = {"n_pairs": len(pairs), "n_same_vendor": int(sum(vend[i] == vend[j] for i, j in pairs)),
                                   "r2_weaker_member_accuracy": reg[0], "r2_weaker_ci": ci(breg[:, 0]), "r2_same_vendor": reg[1],
                                   "coef_same_vendor_given_accuracy": reg[2], "coef_same_vendor_ci": ci(breg[:, 2]),
                                   "coef_accuracy": reg[3], "r2_joint": reg[4]}
    print("\n9. Within-label correlation by pair type (all judges)")
    for k_, v in res["vendor"].items():
        if k_ == "regression":
            continue
        print(f"   {k_:<26}" + (f"{v['n_pairs']:>4} pairs  " if "n_pairs" in v else "            ") + f"{v['mean']:+.3f}  {v['ci']}" + (f"  {v['pairs']}" if v.get("pairs") else ""))
    rg = res["vendor"]["regression"]
    print(f"   over {rg['n_pairs']} critic pairs ({rg['n_same_vendor']} same-vendor): R2 of the weaker member's accuracy = {rg['r2_weaker_member_accuracy']:.2f} {rg['r2_weaker_ci']}, "
          f"R2 of same-vendor = {rg['r2_same_vendor']:.3f}; same-vendor coefficient given accuracy = {rg['coef_same_vendor_given_accuracy']:+.3f} {rg['coef_same_vendor_ci']}")

    # ---- 10. cost against accuracy over every panel that can be formed from the 13 judges ---------------
    ev = SubsetEvaluator(X, s, 4, a.folds, stream(11), qid)
    cost1 = np.array([judges[t]["usd_per_1k_verdicts"] for t in ALL])
    rows = []
    for j in range(1, len(ALL) + 1):
        for T in itertools.combinations(range(len(ALL)), j):
            e = ev.evaluate(T, full=False)
            rows.append((j, float(cost1[list(T)].sum()), e["acc"], e["nll_sum_ml"], sum(1 << i for i in T), e["acc_strict"]))
    rows = np.array(rows)
    order_c = np.lexsort((-rows[:, 2], rows[:, 1]))
    front, best = [], -1.0
    for i in order_c:                                   # Pareto frontier: cheaper and at least as accurate
        if rows[i, 2] > best + 1e-12:
            best = rows[i, 2]
            T = [ALL[b] for b in range(len(ALL)) if int(rows[i, 4]) >> b & 1]
            front.append({"k": int(rows[i, 0]), "usd_per_1k": float(rows[i, 1]), "acc": float(rows[i, 2]), "nll": float(rows[i, 3]), "members": T})
    single = [{"judge": t, "usd_per_1k": float(cost1[i]), "acc": float(rows[i, 2])} for i, t in enumerate(ALL)]
    def panel_row(tags_):
        T = [col[t] for t in tags_]
        e = ev.evaluate(T, full=False)
        return {"k": len(T), "usd_per_1k": float(cost1[T].sum()), "acc": e["acc"], "nll": e["nll_sum_ml"]}
    best_single_i = int(np.argmax(rows[: len(ALL), 2]))
    cheaper_better = [r for r in rows if r[0] > 1 and r[1] < cost1[best_single_i] and r[2] >= rows[best_single_i, 2]]
    beat = rows[(rows[:, 0] > 1) & (rows[:, 2] > rows[best_single_i, 2] + 1e-12)]
    beat_with_best = float(np.mean([(int(r[4]) >> best_single_i) & 1 for r in beat])) if len(beat) else float("nan")
    res["cost"] = {"frontier": front, "single": single, "main_panel": panel_row(MAIN), "second_panel": panel_row(SECOND), "all_panel": panel_row(ALL),
                   "best_single": single[best_single_i], "n_panels": int(len(rows)),
                   "n_multi_panels_cheaper_and_at_least_as_accurate_as_best_single": len(cheaper_better),
                   "share_multi_panels_beating_best_single_acc": float(np.mean(rows[len(ALL):, 2] > rows[best_single_i, 2])),
                   "max_acc_any_panel": float(rows[:, 2].max()), "n_multi_panels": int((rows[:, 0] > 1).sum()), "n_multi_panels_beating_best_single": int(len(beat)),
                   "share_of_those_containing_best_single": beat_with_best,
                   "n_multi_panels_beating_best_single_strict": int(((rows[:, 0] > 1) & (rows[:, 5] > rows[best_single_i, 5] + 1e-12)).sum()),
                   "best_single_acc_strict": float(rows[best_single_i, 5]),
                   "cheapest_panel_beating_best_single": (lambda r: {"usd_per_1k": float(r[1]), "acc": float(r[2]), "k": int(r[0])})(beat[np.argmin(beat[:, 1])]) if len(beat) else None,
                   "points": rows[:, :4].round(4).tolist()}
    print(f"\n10. Cost (USD per 1,000 order-averaged verdicts, list prices) against pooled accuracy, {len(rows)} panels from all judges")
    print(f"   best single judge: {single[best_single_i]}")
    for nm in ("main_panel", "second_panel", "all_panel"):
        v = res["cost"][nm]
        print(f"   {nm:<15} k={v['k']:>2}  ${v['usd_per_1k']:>7.2f}  acc {v['acc']:.3f}  NLL {v['nll']:.3f}")
    print("   Pareto frontier (cost ascending):")
    for f_ in front:
        print(f"     ${f_['usd_per_1k']:>7.2f}  acc {f_['acc']:.3f}  k={f_['k']}  {', '.join(f_['members'])}")
    print(f"   multi-judge panels more accurate than the best single judge: {len(beat)} of {int((rows[:, 0] > 1).sum())}; share of them that contain it: {beat_with_best:.3f}")
    print(f"   multi-judge panels cheaper than the best single judge and at least as accurate: {len(cheaper_better)}; "
          f"share of multi-judge panels more accurate than it: {res['cost']['share_multi_panels_beating_best_single_acc']:.3f}")

    # ---- 11. a panel chosen by cross-validation, scored on held-out questions --------------------------------
    res["selection"] = sl = selection_block(X, s, qid, cost1, [SEED, 12], a.reps, a.folds)
    res["selection_budget"] = sb = selection_block(X, s, qid, cost1, [SEED, 12], a.reps, a.folds, budget=15.0)
    print(f"\n11. Panel selected by inner cross-fitting among {sl['n_subsets']} subsets ({sl['reps']} x {sl['folds']} outer folds, by question)")
    for nm, v in (("any cost", sl), ("at most $15 per 1,000", sb)):
        print(f"   {nm:<22} accuracy {v['acc_selected']:.4f} at ${v['cost_selected']:.2f} (mean size {v['mean_size']:.1f}, {v['n_distinct_panels']} distinct panels, "
              f"{v['share_folds_with_top_judge']:.0%} of folds contain the most accurate judge); that judge alone {v['acc_fixed']:.4f} at ${v['cost_fixed']:.2f}; "
              f"difference {v['diff']['mean']:+.4f} {v['diff']['ci']}; repetitions in which the selected panel is more accurate: {v['share_reps_selected_better']:.0%}")
    print(f"   most frequent choice: {[ALL[j] for j in sl['most_frequent_panel']['members']]} in {sl['most_frequent_panel']['folds']} of {sl['reps'] * sl['folds']} folds")

    # ---- 12. leave one question source out ----------------------------------------------------------------------
    res["domain"] = dm = domain_block(Xf, s, group, ag["top_judge"]["index"])
    print("\n12. Fit on three question sources, test on the fourth (main panel, held-out NLL / accuracy)")
    cols = ("naive_sum", "ess", "sum_ml", "stacking", "best_single", "fixed_single")
    print(f"   {'held out':<11}{'n':>5}" + "".join(f"{nm:>17}" for nm in cols))
    for g, v in dm.items():
        print(f"   {g:<11}{v['n']:>5}" + "".join(f"{v[nm]['nll']:>10.3f} /{100 * v[nm]['acc']:>5.1f}" for nm in cols) + f"   selected judge: {MAIN[v['selected_judge']]}")

    with open(os.path.join(a.out, "judgebench_results.json"), "w") as f:
        json.dump(res, f, indent=1)
    np.savez_compressed(os.path.join(a.out, "judgebench_scores.npz"), X=X, V=Vt, H=H, x_ab=x_ab, x_ba=x_ba,
                        pair_id=np.array([it["pair_id"] for it in items]), group=group, judges=np.array(ALL), qid=qid)
    print(f"\nwrote {a.out}/judgebench_results.json and judgebench_scores.npz")


if __name__ == "__main__":
    main()
