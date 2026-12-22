#!/usr/bin/env python3
"""Simulation suite for pooling the log-likelihood ratios of correlated judges.

Channel model (all experiments):
    H ~ Bernoulli(1/2), s = 2H - 1
    l | H ~ N(s * mu, C),   C_ij = sqrt(2 mu_i) * sqrt(2 mu_j) * R_ij
so each channel is individually calibrated (Var[l_i | H] = 2 E[l_i | H = 1]) and R is the
within-label correlation matrix of the channel log-likelihood ratios.

usage:  python3 -I sim_suite.py <out_dir>
Writes <out_dir>/sim_results.json and prints every table. Seeds are fixed.
"""
import json
import sys

import numpy as np
from scipy.special import expit, log_expit
from scipy.stats import norm

SEED = 20261116
N = 200_000
K = 8
MU = 1.25
CAP = float(np.log(20.0))


# ----------------------------------------------------------------------------- helpers
def ece(p, y, bins=15):
    """Expected calibration error of P(H=1) with equal-width bins."""
    idx = np.minimum((p * bins).astype(int), bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def cal_slope(L, H, iters=30):
    """Slope of a logistic regression of H on the aggregate L (1 = calibrated, <1 = over-confident)."""
    X = np.c_[np.ones_like(L), L]
    w = np.zeros(2)
    for _ in range(iters):
        p = expit(X @ w)
        g = X.T @ (H - p)
        hess = (X * (p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(2)
        w += np.linalg.solve(hess, g)
    return float(w[1])


def metrics(L, H):
    p = expit(L)
    wrong = (L > 0).astype(int) != H
    conf = np.abs(L)
    keep = conf >= np.quantile(conf, 0.10)
    return {
        "mean_llr_h1": float(L[H == 1].mean()),
        "ece": ece(p, H),
        "brier": float(np.mean((p - H) ** 2)),
        "nll": float(-np.mean(np.where(H == 1, log_expit(L), log_expit(-L)))),
        "acc": float(1 - wrong.mean()),
        "sel_risk_90": float(wrong[keep].mean()),
        "slope": cal_slope(L, H),
    }


def const_R(k, rho):
    return (1 - rho) * np.eye(k) + rho * np.ones((k, k))


def draw(rng, n, mu, R):
    """Sample (H, l) from the channel model. mu: (k,), R: (k,k) correlation."""
    mu = np.asarray(mu, float)
    sd = np.sqrt(2 * mu)
    C = R * np.outer(sd, sd)
    H = rng.integers(0, 2, size=n)
    z = rng.standard_normal((n, len(mu))) @ np.linalg.cholesky(C + 1e-12 * np.eye(len(mu))).T
    return H, (2 * H[:, None] - 1) * mu + z, C


def neff(R):
    k = R.shape[0]
    return k * k / R.sum()


def ess(l, R):
    return neff(R) / l.shape[1] * l.sum(axis=1)


def softcap(L_ess, R):
    tau = CAP * np.sqrt(neff(R))
    return tau * np.tanh(L_ess / tau)


def bayes(l, mu, C):
    return 2 * l @ np.linalg.solve(C, np.asarray(mu, float))


def within_label_corr(l, H):
    res = l - np.where(H[:, None] == 1, l[H == 1].mean(axis=0), l[H == 0].mean(axis=0))
    return np.corrcoef(res, rowvar=False)


def fmt(v, d=3):
    return f"{v:.{d}f}"


# ----------------------------------------------------------------------------- A. conformance / pathology table
def exp_mc(rng):
    out: dict = {}
    print("\nA. Monte-Carlo conformance and pathology  (k=8, mu=1.25, n=200,000 per cell)")
    print(f"{'rho':>4} {'method':<14}{'logLR|H=1':>10}{'ECE':>7}{'Brier':>7}{'NLL':>7}{'acc':>7}{'slope':>7}")
    for rho in (0.0, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9):
        R = const_R(K, rho)
        H, l, C = draw(rng, N, np.full(K, MU), R)
        L_ess = ess(l, R)
        votes = (l > 0).sum(axis=1)
        lc = np.clip(l, -CAP, CAP)                      # the same draws with every member capped at log 20
        Rc = within_label_corr(lc, H)                    # correlation of the capped scores, estimated as on real data
        arms = {
            "capped_sum": lc.sum(axis=1),
            "ess_capped": ess(lc, Rc),                   # Eq. (2) and Eq. (5) on the capped scores: all three rules then see identical inputs
            "ess_softcap_capped": softcap(ess(lc, Rc), Rc),
            "naive_sum": l.sum(axis=1),
            "ess": L_ess,
            "ess_softcap": softcap(L_ess, R),
            "bayes": bayes(l, np.full(K, MU), C),
            "single": l[:, 0],
            "mean": l.mean(axis=1),
            # majority vote as a probability: Laplace-smoothed vote share, mapped to log-odds
            "majority": np.log((votes + 1) / (K - votes + 1)),
        }
        out[str(rho)] = cell = {"n_eff": neff(R), "max_abs_ess_minus_bayes": float(np.abs(arms["ess"] - arms["bayes"]).max()),
                                "n_eff_capped": float(neff(Rc)), "share_capped": float((np.abs(l) > CAP).mean())}
        for name, L in arms.items():
            m = metrics(L, H)
            cell[name] = m
            print(f"{rho:>4} {name:<14}{m['mean_llr_h1']:>10.3f}{m['ece']:>7.3f}{m['brier']:>7.3f}{m['nll']:>7.3f}"
                  f"{m['acc']:>7.3f}{m['slope']:>7.3f}")
        print(f"     N_eff={neff(R):.3f}  max|ESS-Bayes|={float(np.abs(arms['ess'] - arms['bayes']).max()):.1e}")
    return out


# ----------------------------------------------------------------------------- B. does the soft cap help?
def exp_cap(rng):
    out: dict = {"misestimated_rho": [], "contamination": []}
    print("\nB1. Correlation under-estimated at calibration time (k=8, mu=1.25): ESS vs ESS + soft cap")
    print(f"{'rho_cal':>8}{'rho_true':>9}  {'ESS: ECE':>9}{'NLL':>7}   {'+cap: ECE':>10}{'NLL':>7}   {'oracle NLL':>10}")
    for rho_cal in (0.1, 0.3):
        for rho_true in (0.1, 0.3, 0.5, 0.7, 0.9):
            if rho_true < rho_cal:
                continue
            R_true, R_cal = const_R(K, rho_true), const_R(K, rho_cal)
            H, l, C = draw(rng, N, np.full(K, MU), R_true)
            a, b = metrics(ess(l, R_cal), H), metrics(softcap(ess(l, R_cal), R_cal), H)
            o = metrics(ess(l, R_true), H)
            out["misestimated_rho"].append({"rho_cal": rho_cal, "rho_true": rho_true, "ess": a, "ess_softcap": b, "oracle": o})
            print(f"{rho_cal:>8}{rho_true:>9}  {a['ece']:>9.3f}{a['nll']:>7.3f}   {b['ece']:>10.3f}{b['nll']:>7.3f}   {o['nll']:>10.3f}")

    print("\nB2. Common-mode failure: with probability eps every channel reports the capped maximum for the WRONG label")
    print("    (k=8, mu=1.25, rho=0.3 on clean items; aggregator calibrated on clean data)")
    print(f"{'eps':>6}  {'capped sum NLL':>15}{'ESS NLL':>9}{'ESS+cap NLL':>12}   loss on a fooled item: capped / ESS / ESS+cap (nats)")
    rho = 0.3
    R = const_R(K, rho)
    for eps in (0.0, 0.005, 0.01, 0.02, 0.05):
        H, l, C = draw(rng, N, np.full(K, MU), R)
        fooled = rng.random(N) < eps
        l[fooled] = -(2 * H[fooled, None] - 1) * CAP          # all channels at the cap, wrong direction
        arms = {"capped_sum": np.clip(l, -CAP, CAP).sum(axis=1), "ess": ess(l, R), "ess_softcap": softcap(ess(l, R), R)}
        row: dict = {"eps": eps}
        for name, L in arms.items():
            row[name] = metrics(L, H)
            s = 2 * H - 1
            row[name]["fooled_item_loss"] = float(-log_expit(s[fooled] * L[fooled]).mean()) if fooled.any() else 0.0
        out["contamination"].append(row)
        print(f"{eps:>6}  {row['capped_sum']['nll']:>15.3f}{row['ess']['nll']:>9.3f}{row['ess_softcap']['nll']:>12.3f}   "
              f"{row['capped_sum']['fooled_item_loss']:.2f} / {row['ess']['fooled_item_loss']:.2f} / {row['ess_softcap']['fooled_item_loss']:.2f}")
    out["tau_at_rho_0.3"] = float(CAP * np.sqrt(neff(R)))
    clean, one = out["contamination"][0], out["contamination"][2]
    cost = clean["ess_softcap"]["nll"] - clean["ess"]["nll"]                       # price of the cap on clean items
    gain = one["ess"]["fooled_item_loss"] - one["ess_softcap"]["fooled_item_loss"]  # saving on a fooled item
    out["break_even_eps"] = float(cost / (gain + cost))
    print(f"    cap costs {cost:.4f} NLL on clean items and saves {gain:.2f} nats on a fooled item: break-even eps = {out['break_even_eps']:.4f}")
    return out


# ----------------------------------------------------------------------------- C. unequal channel strength
def exp_unequal(rng):
    """The correlation form is calibrated for ANY correlation matrix when channels are equally strong, and
    mis-calibrated in either direction when they are not. The strength-weighted form
        c = sum(mu) / (a' R a),  a_i = sqrt(mu_i)        (= kappa * N_eff / k)
    is calibrated in every case. It is computed here from estimated within-label means and correlations,
    as it would be on real data."""
    out = []
    block = np.eye(K)
    block[:6, :6] = 0.8
    np.fill_diagonal(block, 1.0)
    scen = {
        "constant rho=0.5, equal strength": (np.full(K, MU), const_R(K, 0.5)),
        "block (6 clones rho=0.8 + 2 indep.), equal strength": (np.full(K, MU), block),
        "block, strong clones (mu=2) + weak indep. (mu=0.5)": (np.r_[np.full(6, 2.0), np.full(2, 0.5)], block),
        "block, weak clones (mu=0.5) + strong indep. (mu=2)": (np.r_[np.full(6, 0.5), np.full(2, 2.0)], block),
        "5 strong LLM-like (rho=0.9, mu=1.5) + 3 weak tools (mu=0.75)": (
            np.r_[np.full(5, 1.5), np.full(3, 0.75)],
            np.block([[const_R(5, 0.9), np.zeros((5, 3))], [np.zeros((3, 5)), np.eye(3)]])),
    }
    print("\nC. Unequal channel strength: calibration slope (1 = calibrated, <1 over-confident, >1 under-confident)")
    print(f"{'scenario':<62}{'N_eff':>6} | {'corr. form slope':>16}{'kappa':>7}{'ECE':>7}{'NLL':>7} | {'strength-weighted slope':>23}{'ECE':>7}{'NLL':>7} | {'Bayes NLL':>9}")
    for name, (mu, R) in scen.items():
        H, l, C = draw(rng, N, mu, R)
        S = l.sum(axis=1)
        a = np.sqrt(mu)
        kappa = float((a @ a) * R.sum() / (K * (a @ R @ a)))
        lab = l * (2 * H[:, None] - 1)                       # label-oriented scores
        mu_hat, R_hat = lab.mean(axis=0), np.corrcoef(lab, rowvar=False)
        a_hat = np.sqrt(np.clip(mu_hat, 0, None))
        c_sw = mu_hat.sum() / (a_hat @ R_hat @ a_hat)
        m_ess, m_sw, m_bayes = metrics(neff(R_hat) / K * S, H), metrics(c_sw * S, H), metrics(bayes(l, mu, C), H)
        z = np.sqrt(np.asarray(mu) / 2)                      # z_i = Phi^-1(accuracy of member i)
        out.append({"scenario": name, "n_eff": neff(R), "kappa": kappa, "c_corr": float(neff(R_hat) / K), "c_sw": float(c_sw),
                    "ess": m_ess, "ess_sw": m_sw, "bayes": m_bayes,
                    "acc_law_rms": float(norm.cdf(np.sqrt(neff(R)) * np.sqrt(np.mean(z ** 2)))),     # Eq. (4) with the r.m.s. z (kappa = 1)
                    "acc_law_exact": float(norm.cdf(z @ z / np.sqrt(z @ R @ z)))})                   # = Phi(sqrt(kappa N_eff) * r.m.s. z)
        print(f"{name:<62}{neff(R):>6.2f} | {m_ess['slope']:>16.3f}{kappa:>7.3f}{m_ess['ece']:>7.3f}{m_ess['nll']:>7.3f} | "
              f"{m_sw['slope']:>23.3f}{m_sw['ece']:>7.3f}{m_sw['nll']:>7.3f} | {m_bayes['nll']:>9.3f}")
    return out


# ----------------------------------------------------------------------------- D. within-label vs mixture correlation
def exp_pitfall(rng):
    out = []
    print("\nD. Measurement pitfall: correlation estimated within label vs across the labeled mixture (k=8, mu=1.25)")
    print(f"{'rho':>5} | {'within':>7}{'N_eff':>7}{'ECE':>7}{'NLL':>7} | {'mixture':>8}{'closed':>8}{'N_eff':>7}{'ECE':>7}{'NLL':>7}{'slope':>7}")
    off = ~np.eye(K, dtype=bool)
    for rho in (0.0, 0.1, 0.3, 0.5, 0.7):
        R = const_R(K, rho)
        H, l, C = draw(rng, N, np.full(K, MU), R)
        Rw, Rm = within_label_corr(l, H), np.corrcoef(l, rowvar=False)
        closed = (rho * 2 * MU + MU ** 2) / (2 * MU + MU ** 2)
        mw, mm = metrics(ess(l, Rw), H), metrics(ess(l, Rm), H)
        out.append({"rho": rho, "rho_within": float(Rw[off].mean()), "neff_within": float(neff(Rw)),
                    "rho_mixture": float(Rm[off].mean()), "rho_mixture_closed_form": closed, "neff_mixture": float(neff(Rm)),
                    "ess_within": mw, "ess_mixture": mm})
        print(f"{rho:>5} | {Rw[off].mean():>7.3f}{neff(Rw):>7.2f}{mw['ece']:>7.3f}{mw['nll']:>7.3f} | {Rm[off].mean():>8.3f}{closed:>8.3f}"
              f"{neff(Rm):>7.2f}{mm['ece']:>7.3f}{mm['nll']:>7.3f}{mm['slope']:>7.2f}")
    return out


# ----------------------------------------------------------------------------- E. agreement-gate trigger rate
def exp_gate(rng):
    out = []
    print("\nE. Agreement-gate false-trigger rate, |p_ord - sigma(S)| > 0.15 under Gaussian residuals")
    print(f"{'operating point':<34}{'analytic':>9}{'Monte-Carlo':>12}")
    pts = [("(0.09, 0.08, 0.78)", 0.09, 0.08, 0.78), ("+30% sigma_ord", 0.117, 0.08, 0.78), ("+30% sigma_S", 0.09, 0.104, 0.78),
           ("+30% both", 0.117, 0.104, 0.78), ("r = 0.50", 0.09, 0.08, 0.50)]
    for name, so, ss, r in pts:
        sd = np.sqrt(so ** 2 + ss ** 2 - 2 * r * so * ss)
        analytic = 2 * norm.cdf(-0.15 / sd)
        z = rng.standard_normal((N, 2))
        d = so * z[:, 0] - ss * (r * z[:, 0] + np.sqrt(1 - r ** 2) * z[:, 1])
        mc = float((np.abs(d) > 0.15).mean())
        out.append({"point": name, "sigma_ord": so, "sigma_S": ss, "r": r, "analytic": float(analytic), "mc": mc})
        print(f"{name:<34}{100 * analytic:>8.2f}%{100 * mc:>11.2f}%")
    return out


# ----------------------------------------------------------------------------- F. PageRank salience has no useful ceiling
def exp_pagerank():
    out = []
    d = 0.85
    print("\nF. Reverse-PageRank salience on a star (every premise supports one conclusion), d = 0.85")
    print(f"{'|C|':>5}{'max salience':>14}{'1/(|C|(1-d))':>14}{'floor (1-d)/|C|':>17}")
    for n in (6, 10, 15, 20, 50, 100):
        M = np.zeros((n, n))
        M[1:, 0] = 1.0            # premise i -> conclusion 0
        M[0, :] = 1.0 / n         # the conclusion has no out-edge: its mass is spread uniformly
        a = np.ones(n) / n
        for _ in range(1000):
            a = (1 - d) / n + d * M.T @ a
        out.append({"n": n, "max": float(a.max()), "claimed_ceiling": 1 / (n * (1 - d)), "floor": (1 - d) / n, "sum": float(a.sum())})
        print(f"{n:>5}{a.max():>14.3f}{1 / (n * (1 - d)):>14.3f}{(1 - d) / n:>17.4f}")
    chain = []
    for n in (6, 20):                 # chain c1 -> c2 -> ... -> cn: the terminal claim collects the most mass
        M = np.zeros((n, n))
        for i in range(n - 1):
            M[i, i + 1] = 1.0
        M[n - 1, :] = 1.0 / n
        a = np.ones(n) / n
        for _ in range(1000):
            a = (1 - d) / n + d * M.T @ a
        chain.append({"n": n, "terminal": float(a[-1]), "first": float(a[0]), "argmax_is_terminal": bool(a.argmax() == n - 1)})
        print(f"chain |C|={n}: terminal claim {a[-1]:.3f}, first premise {a[0]:.3f}")
    return {"star": out, "chain": chain}


# ----------------------------------------------------------------------------- H. same pairwise correlation, different joint law
def exp_mixture(rng, share=0.3):
    """The guarantees of the correlation form are statements about a jointly Gaussian panel. Here the members keep
    their calibrated Gaussian marginals and their pairwise within-label correlation (= share), but the joint law is a
    mixture: on a fraction `share` of the items all members report one common draw, on the rest they are independent."""
    H = rng.integers(0, 2, size=N)
    s = 2 * H - 1
    e = rng.standard_normal((N, K))
    common = rng.random(N) < share
    e[common] = e[common, :1]
    l = s[:, None] * MU + np.sqrt(2 * MU) * e
    R_hat = within_label_corr(l, H)
    off = ~np.eye(K, dtype=bool)
    m_mix = metrics(ess(l, R_hat), H)
    Hg, lg, _ = draw(rng, N, np.full(K, MU), const_R(K, share))            # jointly Gaussian panel with the same correlation
    m_gau = metrics(ess(lg, within_label_corr(lg, Hg)), Hg)
    z1 = np.sqrt(MU / 2)
    ne = K / (1 + (K - 1) * share)
    out = {"share": share, "rho_hat": float(R_hat[off].mean()), "n_eff_hat": float(neff(R_hat)), "single_slope": cal_slope(l[:, 0], H),
           "single_acc": float(((l[:, 0] > 0).astype(int) == H).mean()), "mixture": m_mix, "gaussian": m_gau,
           "acc_analytic_mixture": float((1 - share) * norm.cdf(np.sqrt(K) * z1) + share * norm.cdf(z1)),
           "acc_law": float(norm.cdf(np.sqrt(ne) * z1))}
    print(f"\nH. Same marginals and pairwise correlation {share}, different joint law (k=8, mu=1.25): Eq. (2) with the estimated correlation")
    print(f"   estimated rho {out['rho_hat']:.3f}, N_eff {out['n_eff_hat']:.2f}; one member: accuracy {out['single_acc']:.3f}, calibration slope {out['single_slope']:.2f}")
    for nm, m in (("mixture (common draw on 30% of items)", m_mix), ("jointly Gaussian", m_gau)):
        print(f"   {nm:<38} acc {m['acc']:.4f}  ECE {m['ece']:.4f}  NLL {m['nll']:.4f}  slope {m['slope']:.3f}")
    print(f"   accuracy: analytic for the mixture {out['acc_analytic_mixture']:.4f}; Eq. (4) from the pairwise correlation {out['acc_law']:.4f}")
    return out


# ----------------------------------------------------------------------------- G. scaling law
def exp_scaling():
    out: dict = {"rows": []}
    print("\nG. Effective jury size N_eff = k / (1 + (k-1) rho) and the gain from one more juror")
    ks = (1, 2, 3, 4, 5, 8, 12, 16, 32, 64)
    print(f"{'rho':>5} " + "".join(f"{'k=' + str(k):>7}" for k in ks) + f"{'ceiling':>9}")
    for rho in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7):
        row = [k / (1 + (k - 1) * rho) for k in ks]
        out["rows"].append({"rho": rho, "k": list(ks), "n_eff": row, "ceiling": (1 / rho if rho else None)})
        print(f"{rho:>5} " + "".join(f"{v:>7.2f}" for v in row) + f"{(1 / rho if rho else float('inf')):>9.2f}")
    # accuracy law under the equal-strength Gaussian model: acc(k) = Phi( sqrt(N_eff) * z1 ),  z1 = Phi^-1(acc of one judge)
    acc1 = float(norm.cdf(np.sqrt(MU / 2)))
    out["single_judge_acc_mu_1.25"] = acc1
    print(f"single-judge accuracy at mu=1.25: {acc1:.4f};  panel accuracy Phi(sqrt(N_eff) z1):")
    for rho in (0.0, 0.3, 0.5):
        accs = [float(norm.cdf(np.sqrt(k / (1 + (k - 1) * rho)) * norm.ppf(acc1))) for k in (1, 2, 4, 8, 16, 64)]
        lim = float(norm.cdf(norm.ppf(acc1) / np.sqrt(rho))) if rho else 1.0
        out[f"acc_law_rho_{rho}"] = {"k": [1, 2, 4, 8, 16, 64], "acc": accs, "limit": lim}
        print(f"  rho={rho}: " + " ".join(f"k={k}:{a:.3f}" for k, a in zip((1, 2, 4, 8, 16, 64), accs)) + f"  limit {lim:.3f}")
    return out


def main():
    out_dir = sys.argv[1]
    rng = np.random.default_rng(SEED)
    res: dict = {"seed": SEED, "n_per_cell": N, "k": K, "mu": MU, "cap": CAP}
    res["mc"] = exp_mc(rng)
    res["cap"] = exp_cap(rng)
    res["unequal"] = exp_unequal(rng)
    res["pitfall"] = exp_pitfall(rng)
    res["gate"] = exp_gate(rng)
    res["pagerank"] = exp_pagerank()
    res["scaling"] = exp_scaling()
    res["mixture"] = exp_mixture(rng)             # drawn last, so that the random numbers of the experiments above are unchanged
    with open(f"{out_dir}/sim_results.json", "w") as f:
        json.dump(res, f, indent=1)
    print(f"\nwrote {out_dir}/sim_results.json")


if __name__ == "__main__":
    main()
