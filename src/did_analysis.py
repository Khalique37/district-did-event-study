"""Difference-in-differences for a district-year panel.

Reads a CSV with columns: district, year, treated (0/1, fixed per district), ln_outcome, covariate.
Writes tables (CSV) and two figures to --out.

What it does
  1. Two-way fixed effects DiD with standard errors clustered by district.
  2. Event study: one coefficient per year relative to the year before treatment.
  3. Pre-trend check: joint test that all pre-treatment event-study coefficients are zero.
  4. Placebo test: pretend treatment started earlier, using only pre-treatment years.
  5. Permutation test: reassign 'treated' at random across districts many times.
"""
import argparse
import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def twfe(df, treat_year):
    d = df.copy()
    d["did"] = d.treated * (d.year >= treat_year).astype(int)
    m = smf.ols("ln_outcome ~ did + C(district) + C(year)", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": d["district"]})
    ci = m.conf_int().loc["did"]
    return dict(estimate=m.params["did"], se=m.bse["did"], p=m.pvalues["did"],
                ci_low=ci[0], ci_high=ci[1], n_obs=int(m.nobs), n_districts=d.district.nunique())


def event_study(df, treat_year):
    d = df.copy()
    d["rel"] = d.year - treat_year
    ref = -1
    rels = sorted(r for r in d.rel.unique() if r != ref)
    names = {}
    for r in rels:
        n = f"ev_{'m' if r < 0 else 'p'}{abs(r)}"
        d[n] = ((d.rel == r) & (d.treated == 1)).astype(int)
        names[r] = n
    f = "ln_outcome ~ " + " + ".join(names.values()) + " + C(district) + C(year)"
    m = smf.ols(f, data=d).fit(cov_type="cluster", cov_kwds={"groups": d["district"]})
    ci = m.conf_int()
    out = pd.DataFrame({"rel_year": rels,
                        "estimate": [m.params[names[r]] for r in rels],
                        "se": [m.bse[names[r]] for r in rels],
                        "ci_low": [ci.loc[names[r], 0] for r in rels],
                        "ci_high": [ci.loc[names[r], 1] for r in rels]})
    out = pd.concat([out, pd.DataFrame([dict(rel_year=ref, estimate=0.0, se=0.0, ci_low=0.0, ci_high=0.0)])]) \
        .sort_values("rel_year").reset_index(drop=True)
    pre = [names[r] for r in rels if r < 0]
    wald = m.wald_test(", ".join(f"{n} = 0" for n in pre), scalar=True) if pre else None
    pre_test = dict(chi2=float(wald.statistic), df=len(pre), p=float(wald.pvalue)) if pre else None
    return out, pre_test


def placebo(df, treat_year, shift=4):
    d = df[df.year < treat_year].copy()
    fake = treat_year - shift
    r = twfe(d, fake)
    r["fake_treat_year"] = fake
    return r


def permutation(df, treat_year, reps=499, seed=20261226):
    rng = np.random.default_rng(seed)
    real = twfe(df, treat_year)["estimate"]
    ids = df.district.unique()
    k = int(df.groupby("district").treated.first().sum())
    d = df.copy()
    post = (d.year >= treat_year).astype(int).values
    draws = []
    for _ in range(reps):
        pick = set(rng.choice(ids, k, replace=False))
        d["treated"] = d.district.isin(pick).astype(int)
        d["did"] = d.treated * post
        m = smf.ols("ln_outcome ~ did + C(district) + C(year)", data=d).fit()
        draws.append(m.params["did"])
    draws = np.array(draws)
    p = (1 + np.sum(np.abs(draws) >= abs(real))) / (reps + 1)
    return dict(estimate=real, perm_p=p, reps=reps)


def plot_event(es, path, treat_year):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.axhline(0, color="grey", lw=0.8)
    ax.axvline(-0.5, color="grey", lw=0.8, ls="--")
    ax.errorbar(es.rel_year, es.estimate, yerr=[es.estimate - es.ci_low, es.ci_high - es.estimate],
                fmt="o-", color="#1f4e79", capsize=2, lw=1)
    ax.set_xlabel(f"Years relative to {treat_year} (reference: year before)")
    ax.set_ylabel("Effect on log outcome")
    ax.set_title("Event study (fake data)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_means(df, path, treat_year):
    g = df.groupby(["year", "treated"]).ln_outcome.mean().unstack()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(g.index, g[0], label="Comparison districts", color="#7f7f7f")
    ax.plot(g.index, g[1], label="Treated districts", color="#1f4e79")
    ax.axvline(treat_year - 0.5, color="grey", ls="--", lw=0.8)
    ax.set_xlabel("Year")
    ax.set_ylabel("Mean log outcome")
    ax.set_title("Group means (fake data)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--perm-reps", type=int, default=499)
    a = ap.parse_args()
    df = pd.read_csv(a.data)
    treat_year = int(df.treat_year.iloc[0])
    os.makedirs(a.out, exist_ok=True)

    main_res = twfe(df, treat_year)
    es, pre = event_study(df, treat_year)
    plc = placebo(df, treat_year)
    perm = permutation(df, treat_year, a.perm_reps)

    pd.DataFrame([main_res]).to_csv(f"{a.out}/T1_twfe_did.csv", index=False)
    es.to_csv(f"{a.out}/T2_event_study.csv", index=False)
    pd.DataFrame([pre]).to_csv(f"{a.out}/T3_pretrend_test.csv", index=False)
    pd.DataFrame([plc]).to_csv(f"{a.out}/T4_placebo.csv", index=False)
    pd.DataFrame([perm]).to_csv(f"{a.out}/T5_permutation.csv", index=False)
    plot_event(es, f"{a.out}/fig1_event_study.png", treat_year)
    plot_means(df, f"{a.out}/fig2_group_means.png", treat_year)

    print(f"DiD estimate {main_res['estimate']:.3f} (SE {main_res['se']:.3f}, p={main_res['p']:.3f})")
    print(f"Pre-trend joint test p={pre['p']:.3f}")
    print(f"Placebo (treatment {plc['fake_treat_year']}) estimate {plc['estimate']:.3f}, p={plc['p']:.3f}")
    print(f"Permutation p={perm['perm_p']:.3f}")


if __name__ == "__main__":
    main()
