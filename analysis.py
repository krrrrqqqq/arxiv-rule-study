"""Estimates, tables and figures for the study of arXiv's 2025 rule on CS review and position papers.

Input  : data/*.csv (monthly counts only; no paper identifiers, no author names)
Output : results/results.json, results/tables.md, figures/fig1..fig4 (PNG)
Run    : python analysis.py          (about 20 s; numpy, pandas, scipy, statsmodels, matplotlib)
"""
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.proportion import proportion_confint

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
DATA, RES, FIG = HERE / "data", HERE / "results", HERE / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

M = pd.read_csv(DATA / "arxiv_monthly_series.csv")
months = sorted(M.ym.unique())
T = {m: i + 1 for i, m in enumerate(months)}          # Jan 2023 = 1
M["t"] = M.ym.map(T)
M["both"] = M.rev + M.d                               # marked in the title or in the abstract
EV, LAST = T["2025-11"], T["2026-11"]                 # first full month under the rule; last complete month
S3 = ["Math", "Physics", "Stat"]                      # controls: primary section, no CS cross-listing
XL = ["Math_x", "Physics_x", "Stat_x", "EESS_x", "Other_x"]
R = {}


# ---------------------------------------------------------------- helpers
def share(groups, num="rev", upto=LAST):
    x = M[M.g.isin(groups) & (M.t <= upto)].groupby("t")[[num, "n"]].sum()
    return 100 * x[num] / x.n


def fit(y, X, lag=3):
    return sm.OLS(y, sm.add_constant(X)).fit(
        cov_type="HAC", cov_kwds={"maxlags": lag, "use_correction": True}, use_t=True)


def its(y, ev=EV, lag=3, season=False, trend=True, drop=()):
    """Segmented regression. Returns the model and the mean effect over the post period."""
    d = pd.DataFrame({"y": y})
    d["t"] = d.index
    d = d[~d.t.isin(drop)]
    d["post"] = (d.t >= ev).astype(int)
    d["ta"] = (d.t - ev) * d.post
    X = ["post"] + (["t", "ta"] if trend else [])
    if season:
        d["s"], d["c"] = np.sin(2 * np.pi * d.t / 12), np.cos(2 * np.pi * d.t / 12)
        X += ["s", "c"]
    A = d[X]
    m = fit(d.y, A, lag)
    if not trend:
        return m, est(m, "post")
    r = np.zeros(len(X) + 1)
    r[1 + X.index("post")] = 1
    r[1 + X.index("ta")] = d.ta[d.post == 1].mean()
    q = m.t_test(r)
    return m, [float(np.ravel(q.effect)[0]), *map(float, np.ravel(q.conf_int())), float(np.ravel(q.pvalue)[0])]


def est(m, k):
    lo, hi = m.conf_int().loc[k]
    return [float(m.params[k]), float(lo), float(hi), float(m.pvalues[k])]


def qp(x, num="rev", den="n", ev=EV, lag=3, season=True, seed=0):
    """Quasi-Poisson segmented model with an offset; observed / predicted count after the rule."""
    x = x.copy()
    x["post"] = (x.t >= ev).astype(int)
    x["ta"] = (x.t - ev) * x.post
    x["tc"] = x.t - ev
    f = f"{num} ~ tc + post + ta" + (" + np.sin(2*np.pi*t/12) + np.cos(2*np.pi*t/12)" if season else "")
    m = smf.glm(f, x, family=sm.families.Poisson(), offset=np.log(x[den])).fit(
        cov_type="HAC", cov_kwds={"maxlags": lag}, scale="X2")
    X = np.asarray(m.model.exog)
    nm = m.model.exog_names
    X0 = X.copy()
    X0[:, [nm.index("post"), nm.index("ta")]] = 0
    p = (x.post == 1).values
    o = np.log(x[den].values)
    mu0 = np.exp(X0 @ m.params.values + o)
    B = np.random.default_rng(seed).multivariate_normal(m.params, m.cov_params(), 4000)
    cf = np.exp(B @ X0[p].T + o[p]).sum(1)
    ratio = np.exp(B @ X[p].T + o[p]).sum(1) / cf
    lev = B[:, nm.index("post")]
    ci = m.conf_int().loc["post"]
    obs, pred = float(x[num][p].sum()), float(mu0[p].sum())
    return {"level": [math.exp(m.params["post"]), math.exp(ci[0]), math.exp(ci[1])],
            "obs": int(obs), "pred": [pred, *np.percentile(cf, [2.5, 97.5])],
            "ratio": [obs / pred, *np.percentile(ratio, [2.5, 97.5])],
            "_draws": (ratio, np.exp(lev)), "_mu0": pd.Series(mu0, index=x.t.values)}


def arx(groups, upto=LAST):
    return M[M.g.isin(groups) & (M.t <= upto)].groupby("t")[["n", "rev", "sv", "rv", "ov", "po", "d", "sy", "both"]].sum().reset_index()


def wilson(k, n):
    lo, hi = proportion_confint(k, n, method="wilson")
    return [int(k), int(n), k / n, float(lo), float(hi)]


def pub(r):
    return {k: v for k, v in r.items() if not k.startswith("_")}


# ---------------------------------------------------------------- arXiv: levels
CS = share(["CS"])
CT = {s: share([s]) for s in S3}
CTRL = pd.concat(CT.values(), axis=1).mean(axis=1)
POOL = share(S3)
DD = CS - CTRL

cs = M[M.g == "CS"]
tot = lambda q: [int(q.rev.sum()), int(q.n.sum())]
R["papers_to_nov2026"] = int(M[M.t <= LAST].n.sum())
R["cs_counts"] = {"pre": tot(cs[cs.t < EV]), "post": tot(cs[(cs.t >= EV) & (cs.t <= LAST)])}
R["mean_monthly_share"] = {k: [float(v[v.index < EV].mean()), float(v[v.index >= EV].mean())]
                           for k, v in {"CS": CS, **CT, "Pool": POOL}.items()}
R["cs_share_by_month"] = {months[t - 1]: round(float(v), 3) for t, v in CS.items()}
a, b = cs[(cs.ym >= "2024-11") & (cs.ym <= "2025-10")], cs[(cs.ym >= "2025-11") & (cs.ym <= "2026-10")]
ra = (b.rev.sum() / b.n.sum()) / (a.rev.sum() / a.n.sum())
se = math.sqrt(1 / b.rev.sum() - 1 / b.n.sum() + 1 / a.rev.sum() - 1 / a.n.sum())
R["cs_12m"] = {"before": tot(a), "after": tot(b), "ratio": [ra, ra * math.exp(-1.96 * se), ra * math.exp(1.96 * se)]}

# segmented regression, CS
R["its_cs"] = {}
for k, kw in {"base": {}, "seasonal": dict(season=True), "lag6": dict(lag=6), "no_trend": dict(trend=False),
              "drop_Aug_Dec_2025": dict(drop=range(EV - 3, EV + 2)), "drop_Oct_Nov_2025": dict(drop=(EV - 1, EV))}.items():
    m, av = its(CS, **kw)
    R["its_cs"][k] = {"level": est(m, "post"), "mean_effect": av}
m, av = its(CS)
R["its_cs"]["base"].update(pre_slope=est(m, "t"), dw=float(sm.stats.stattools.durbin_watson(m.resid)))
R["its_controls"] = {s: est(its(CT[s])[0], "post") for s in S3}

# difference in differences
R["did"] = {}
for k, c in {"mean3": CTRL, "pooled": POOL}.items():
    d = CS - c
    pre = d[d.index < EV]
    tr = fit(pre, pd.DataFrame({"t": pre.index.astype(float)}, index=pre.index))
    m1, a1 = its(d)
    m2, a2 = its(d, season=True)
    R["did"][k] = {"simple": est(its(d, trend=False)[0], "post"), "trend_level": est(m1, "post"), "trend_mean": a1,
                   "season_level": est(m2, "post"), "season_mean": a2, "pre_trend": est(tr, "t")}

# fall before the announcement: a separate step for Aug-Oct 2025
R["late"] = {}
for k, y in {"CS": CS, "DiD": DD}.items():
    for sname, seas in {"base": False, "seasonal": True}.items():
        c = pd.DataFrame({"y": y})
        c["t"] = c.index
        c["late"] = ((c.t >= EV - 3) & (c.t < EV)).astype(int)
        c["post"] = (c.t >= EV).astype(int)
        c["ta"] = (c.t - EV) * c.post
        X = ["t", "late", "post", "ta"]
        if seas:
            c["s"], c["c"] = np.sin(2 * np.pi * c.t / 12), np.cos(2 * np.pi * c.t / 12)
            X += ["s", "c"]
        m = fit(c.y, c[X])
        q = m.t_test("post - late = 0")
        R["late"][f"{k}_{sname}"] = {"late": est(m, "late"),
                                     "post_minus_late": [float(np.ravel(q.effect)[0]), *map(float, np.ravel(q.conf_int()))]}

# placebo dates and placebo sections
R["placebo"] = {}
for k, y in {"CS": CS, "DiD": DD}.items():
    pre = y[y.index < EV]
    m, av = its(pre, ev=EV - 12)
    P = []
    for e in range(10, EV - 6):
        q = its(pre, ev=e)[0]
        P.append((months[e - 1], float(q.params["post"]), float(q.pvalues["post"])))
    L = np.array([x[1] for x in P])
    pv = np.array([x[2] for x in P])
    R["placebo"][k] = {"nov2024": est(m, "post"), "n": len(P), "first": P[0][0], "last": P[-1][0],
                       "max_abs": float(abs(L).max()), "min": float(L.min()), "rejected_5pct": int((pv < .05).sum()),
                       "rejected_negative": int(((pv < .05) & (L < 0)).sum())}
R["placebo_section"] = {s: est(its(CT[s] - share([k for k in S3 if k != s]))[0], "post") for s in S3}

# event study in three-month periods, base Nov 2024 - Jan 2025
q = (DD.index - EV) // 3
D = pd.get_dummies(pd.Series(q, index=DD.index)).drop(columns=[-5]).astype(float)
D.columns = [f"q{c}" for c in D.columns]
m = fit(DD, D)
R["event_study"] = {c[1:]: est(m, c)[:3] for c in D.columns}

# relative effects
R["relative"] = {}
Q = {}
for k, num in {"all": "rev", "survey": "sv", "review": "rv", "overview": "ov", "position": "po", "abstract_only": "d",
               "synonyms": "sy", "title_or_abstract": "both"}.items():
    Q[k] = qp(arx(["CS"]), num)
Q["controls"] = qp(arx(S3))
Q["cs_secondary"] = qp(arx(XL))
Q["non_cs_spill"] = qp(arx(["Stat", "EESS", "Other"]))
R["relative"] = {k: pub(v) for k, v in Q.items()}
a1, b1 = qp(arx(["CS"]), seed=1)["_draws"]
a2, b2 = qp(arx(S3), seed=2)["_draws"]
R["ratio_of_ratios"] = {
    "obs_pred": [Q["all"]["ratio"][0] / Q["controls"]["ratio"][0], *np.percentile(a1 / a2, [2.5, 97.5])],
    "level": [Q["all"]["level"][0] / Q["controls"]["level"][0], *np.percentile(b1 / b2, [2.5, 97.5])]}
y = share(XL)
x = M[M.g.isin(XL)]
R["cross_listed"] = {"pre": tot(x[x.t < EV]), "post": tot(x[(x.t >= EV) & (x.t <= LAST)]),
                     "mean_share": [float(y[y.index < EV].mean()), float(y[y.index >= EV].mean())]}

# evidence of publication in the metadata
W3 = {"nov23_oct24": ("2023-11", "2024-10"), "nov24_oct25": ("2024-11", "2025-10"), "nov25_oct26": ("2025-11", "2026-10")}
G = {k: cs[(cs.ym >= u) & (cs.ym <= v)][["n", "rev", "rvp", "rvc", "nrp", "nrc"]].sum() for k, (u, v) in W3.items()}
R["evidence"] = {k: {"marked_any": wilson(g.rvp, g.rev), "other_any": wilson(g.nrp, g.n - g.rev),
                     "marked_comment": wilson(g.rvc, g.rev)} for k, g in G.items()}


def dd4(k1, n1, k0, n0, K1, N1, K0, N0):
    e = (k1 / n1 - k0 / n0) - (K1 / N1 - K0 / N0)
    s = math.sqrt(sum(p * (1 - p) / n for p, n in [(k1 / n1, n1), (k0 / n0, n0), (K1 / N1, N1), (K0 / N0, N0)]))
    return [100 * e, 100 * (e - 1.96 * s), 100 * (e + 1.96 * s)]


g0, g1 = G["nov24_oct25"], G["nov25_oct26"]
R["evidence"]["did_any"] = dd4(g1.rvp, g1.rev, g0.rvp, g0.rev, g1.nrp, g1.n - g1.rev, g0.nrp, g0.n - g0.rev)
R["evidence"]["did_comment"] = dd4(g1.rvc, g1.rev, g0.rvc, g0.rev, g1.nrc, g1.n - g1.rev, g0.nrc, g0.n - g0.rev)

# categories and weeks
K = pd.read_csv(DATA / "cs_categories.csv")
K["ratio"] = (K.rev1 / K.n1) / (K.rev0 / K.n0)
s = np.sqrt(1 / K.rev0 + 1 / K.rev1)
K["lo"], K["hi"] = K.ratio * np.exp(-1.96 * s), K.ratio * np.exp(1.96 * s)
R["categories"] = {r.cat: {"before": 100 * r.rev0 / r.n0, "after": 100 * r.rev1 / r.n1, "ratio": [r.ratio, r.lo, r.hi],
                           "rev0": int(r.rev0)} for r in K.itertuples()}
W = pd.read_csv(DATA / "cs_weekly.csv")
w0, w1 = W[W.week <= "2025-10-27"].tail(8), W[W.week > "2025-10-27"].head(8)
R["weekly"] = {"before": wilson(w0.rev.sum(), w0.n.sum()), "after": wilson(w1.rev.sum(), w1.n.sum()),
               "abstract_before": wilson(w0.d.sum(), w0.n.sum()), "abstract_after": wilson(w1.d.sum(), w1.n.sum())}

# ---------------------------------------------------------------- other servers (OpenAlex)
O = pd.read_csv(DATA / "openalex_monthly_long.csv").pivot_table(
    index=["server", "month"], columns="kind", values="count", fill_value=0).reset_index()
idx = pd.MultiIndex.from_product([O.server.unique(), months], names=["server", "month"])
O = O.set_index(["server", "month"]).reindex(idx, fill_value=0).reset_index()
O["t"] = O.month.map(T)
O["server"] = O.server.replace({"Zenodo (CERN European Organization for Nuclear Research)": "Zenodo",
                                "Engineering Archive (engrXiv)": "engrXiv"})
O["one"] = 1.0
SIX = ["Preprints.org", "Research Square", "Zenodo", "HAL", "Authorea", "engrXiv"]


def oa(servers, den, upto=LAST):
    x = O[O.server.isin(servers) & (O.t <= upto)].groupby("t")[["rev", "all"]].sum().reset_index()
    x["one"] = 1.0
    return qp(x, "rev", den)


R["servers"] = {}
for k, sv, up in [("six", SIX, LAST), ("six_without_zenodo", [s for s in SIX if s != "Zenodo"], LAST),
                  ("Preprints.org", ["Preprints.org"], LAST), ("Research Square", ["Research Square"], LAST),
                  ("Zenodo", ["Zenodo"], LAST), ("TechRxiv_to_Feb2026", ["TechRxiv"], T["2026-02"])]:
    u = O[O.server.isin(sv)]
    c0 = u[(u.month >= "2024-11") & (u.month <= "2025-10")][["rev", "all"]].sum()
    c1 = u[(u.month >= "2025-11") & (u.month <= "2026-10") & (u.t <= up)][["rev", "all"]].sum()
    R["servers"][k] = {"before_12m": [int(c0.rev), int(c0["all"])], "after_12m": [int(c1.rev), int(c1["all"])],
                       "count": pub(oa(sv, "one", up)), "share": pub(oa(sv, "all", up))}

z = O[O.server.isin(SIX) & (O.t <= LAST)].groupby("t")[["rev", "all"]].sum()
ex = (z.rev - oa(SIX, "one")["_mu0"]).loc[EV:]
R["servers"]["six"]["cumulative_excess"] = {months[t - 1]: round(float(v), 1) for t, v in ex.cumsum().items()}

(RES / "results.json").write_text(json.dumps(R, indent=1, default=float))


# ---------------------------------------------------------------- tables
def f3(v, d=2, sign=True):
    s = "+" if sign else ""
    return f"{v[0]:{s}.{d}f} [{v[1]:{s}.{d}f}, {v[2]:{s}.{d}f}]"


t = ["# Result tables", "", "## Change in the monthly share of title-marked papers (percentage points, 95% CI)", "",
     "| Model | CS alone | CS minus controls |", "|---|---|---|",
     f"| Step at Nov 2025, no trend | {f3(R['its_cs']['no_trend']['level'])} | {f3(R['did']['mean3']['simple'])} |",
     f"| Step, linear trends | {f3(R['its_cs']['base']['level'])} | {f3(R['did']['mean3']['trend_level'])} |",
     f"| Mean over 13 months, linear trends | {f3(R['its_cs']['base']['mean_effect'])} | {f3(R['did']['mean3']['trend_mean'])} |",
     f"| Mean over 13 months, trends and season | {f3(R['its_cs']['seasonal']['mean_effect'])} | {f3(R['did']['mean3']['season_mean'])} |",
     "", "## Observed and predicted papers, Nov 2025 - Nov 2026 (quasi-Poisson)", "",
     "| Series | Observed | Predicted | Ratio | Step at the rule |", "|---|---|---|---|---|"]
for k, v in R["relative"].items():
    t.append(f"| {k} | {v['obs']} | {v['pred'][0]:.0f} | {f3(v['ratio'], 2, False)} | {f3(v['level'], 2, False)} |")
t += ["", "## Other servers, computer science preprints in OpenAlex", "",
      "| Server | 12 months before | 12 months after | Count, observed / predicted | Share, observed / predicted |", "|---|---|---|---|---|"]
for k, v in R["servers"].items():
    t.append(f"| {k} | {v['before_12m'][0]} of {v['before_12m'][1]} | {v['after_12m'][0]} of {v['after_12m'][1]} | "
             f"{f3(v['count']['ratio'], 2, False)} | {f3(v['share']['ratio'], 2, False)} |")
(RES / "tables.md").write_text("\n".join(t) + "\n")

# ---------------------------------------------------------------- figures
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9,
                     "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight"})
BLUE, GR = "#1F5FA8", "#6B6B6B"
xl = [k for k in range(1, LAST + 1) if months[k - 1].endswith(("-01", "-07"))]
RULE = dict(color="black", lw=0.9, ls=(0, (3, 2)), zorder=1)
ROT = dict(rotation=45, ha="right", rotation_mode="anchor")
tt = np.arange(1, LAST + 1)

fig, ax = plt.subplots(figsize=(3.45, 2.75), layout="constrained")
ax.axvline(EV - 0.5, **RULE)
ax.plot(CS.index, CS, color=BLUE, lw=1.6, marker="o", ms=2.8, label="Computer science", zorder=4)
m = its(CS)[0]
ax.plot(tt[EV - 1:], (m.params["const"] + m.params["t"] * tt)[EV - 1:], color=BLUE, lw=1.2, ls=(0, (4, 2)),
        label="Computer science, pre-rule trend", zorder=3)
for sec, mk, c, lab in [("Stat", "^", "#8C8C8C", "Statistics"), ("Physics", "s", "#4D4D4D", "Physics"), ("Math", "D", "#A06A2C", "Mathematics")]:
    ax.plot(CT[sec].index, CT[sec], lw=0.9, marker=mk, ms=2.1, color=c, label=lab, zorder=2)
ax.set_xticks(xl, [months[k - 1] for k in xl], **ROT)
ax.set(ylim=(-0.1, 3.3), xlim=(0, LAST + 1), ylabel="Title-marked reviews and\nposition papers (% of new papers)")
ax.text(EV - 1.1, 3.2, "rule announced,\n31 Oct 2025", ha="right", va="top", fontsize=7)
fig.legend(loc="outside lower center", ncols=2, handlelength=2.4, columnspacing=1.0)
fig.savefig(FIG / "fig1_series.png")
plt.close(fig)

fig, axs = plt.subplots(2, 1, figsize=(3.45, 4.0), layout="constrained")
ax = axs[0]
ax.axhline(0, color=GR, lw=0.7)
ax.axvline(-0.5, **RULE)
for k, (e, l, h) in R["event_study"].items():
    k = int(k)
    c = BLUE if k >= 0 else GR
    ax.plot([k, k], [l, h], color=c, lw=1.1)
    ax.plot(k, e, marker="o" if k >= 0 else "s", ms=4, color=c, mec="white", mew=0.4)
ax.plot(-5, 0, marker="s", ms=4, mfc="white", mec=GR)
ax.set_xticks(range(-12, 5, 2), [months[max(EV - 1 + 3 * k, 0)] for k in range(-12, 5, 2)], **ROT)
ax.set(ylabel="CS minus controls,\nchange (pct. points)", xlabel="Three-month period starting", ylim=(-1.8, 1.6))
ax.text(-0.27, 1.02, "a", transform=ax.transAxes, fontsize=10, fontweight="bold")
ax = axs[1]
i = np.arange(len(W))
lo, hi = proportion_confint(W.rev, W.n, method="wilson")
ax.axvline(list(W.week).index("2025-10-27") + 0.5, **RULE)
ax.fill_between(i, 100 * lo, 100 * hi, color=BLUE, alpha=0.18, lw=0, label="95% interval")
ax.plot(i, 100 * W.rev / W.n, color=BLUE, lw=1.3, marker="o", ms=2.6, label="weekly share")
ax.set_xticks(i[::5], [x[2:] for x in W.week[::5]], **ROT)
ax.set(ylim=(0, 3.4), ylabel="Title-marked share\nof CS papers (%)", xlabel="Week starting (yy-mm-dd)")
ax.legend(loc="upper right")
ax.text(-0.27, 1.02, "b", transform=ax.transAxes, fontsize=10, fontweight="bold")
fig.savefig(FIG / "fig2_timing.png")
plt.close(fig)

LAB = {"cs.CV": "Computer vision", "cs.LG": "Machine learning", "cs.CL": "Comput. and language", "cs.AI": "Artificial intelligence",
       "cs.RO": "Robotics", "cs.CR": "Security", "cs.HC": "Human-computer int.", "cs.SE": "Software engineering",
       "cs.IR": "Information retrieval", "cs.CY": "Computers and society", "cs.DC": "Distributed computing", "cs.NI": "Networking"}
K2 = K[K.rev0 >= 30].sort_values("ratio")
yy = np.arange(len(K2))
fig, ax = plt.subplots(figsize=(3.45, 2.7), layout="constrained")
ax.axvline(1, color="black", lw=0.8)
ax.axvline(ra, color=BLUE, lw=0.9, ls=(0, (3, 2)))
ax.hlines(yy, K2.lo, K2.hi, color=GR, lw=1.1)
ax.plot(K2.ratio, yy, "o", ms=4, color=BLUE, mec="white", mew=0.4)
ax.set_yticks(yy, [f"{LAB.get(c, c)} ({c})" for c in K2.cat])
ax.set_xscale("log")
ax.set_xticks([0.1, 0.2, 0.5, 1.0], ["0.1", "0.2", "0.5", "1"])
ax.minorticks_off()
ax.grid(axis="x", color="#E3E3E3", lw=0.6)
ax.set_axisbelow(True)
ax.set(xlim=(0.1, 1.25), ylim=(len(K2) - 0.4, -1.5), xlabel="Share after / share before (log)")
ax.text(ra * 1.05, -0.55, f"all CS, {ra:.2f}", fontsize=7, color=BLUE, va="bottom")
fig.savefig(FIG / "fig3_categories.png")
plt.close(fig)

fig, axs = plt.subplots(2, 1, figsize=(3.45, 3.9), layout="constrained", sharex=True)
ax = axs[0]
ax.axvline(EV - 0.5, **RULE)
for sv, mk, c in [("Zenodo", "s", "#4D4D4D"), ("Preprints.org", "^", "#C8650A"), ("Research Square", "D", BLUE), ("TechRxiv", "v", "#7A5195")]:
    z = O[(O.server == sv) & (O.t <= (T["2026-02"] if sv == "TechRxiv" else LAST))]
    ax.plot(z.t, z.rev, color=c, lw=1.2, marker=mk, ms=2.4, label=sv + (" (to Feb 2026)" if sv == "TechRxiv" else ""))
ax.set(ylabel="Review preprints\nper month", ylim=(-2, 92))
ax.legend(loc="upper left")
ax.text(-0.22, 1.02, "a", transform=ax.transAxes, fontsize=10, fontweight="bold")
ax = axs[1]
ax.axvline(EV - 0.5, **RULE)
g6 = O[O.server.isin(SIX) & (O.t <= LAST)].groupby("t")[["rev", "all"]].sum()
mu = oa(SIX, "all")["_mu0"]
ax.plot(g6.index, 100 * g6.rev / g6["all"], color="black", lw=1.2, marker="o", ms=2.4, label="six servers, observed")
ax.plot(tt[EV - 1:], (100 * mu / g6["all"]).values[EV - 1:], color="black", lw=1.1, ls=(0, (4, 2)), label="expected from pre-rule trend")
ax.set(ylabel="Reviews, % of CS\npreprints on servers", ylim=(0, 9.5), xlim=(0, LAST + 1))
ax.set_xticks(xl, [months[k - 1] for k in xl], **ROT)
ax.legend(loc="upper left")
ax.text(-0.22, 1.02, "b", transform=ax.transAxes, fontsize=10, fontweight="bold")
fig.savefig(FIG / "fig4_displacement.png")
plt.close(fig)

if __name__ == "__main__":
    print((RES / "tables.md").read_text())
