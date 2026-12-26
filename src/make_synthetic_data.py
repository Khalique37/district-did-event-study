"""Make a fake district-year panel so the analysis can be run without any real data.

Every number here is random. The 'true' effect is set by the user so you can check
that the estimator finds it. Nothing in this file says anything about the real CPEC.
"""
import argparse
import os
import numpy as np
import pandas as pd


def make_panel(n_districts=120, start=2005, end=2023, treat_year=2015, share_treated=0.3,
               true_effect=0.08, pretrend_gap=0.0, seed=20261226):
    rng = np.random.default_rng(seed)
    years = np.arange(start, end + 1)
    ids = [f"D{i:03d}" for i in range(n_districts)]
    n_treated = int(round(share_treated * n_districts))
    treated = np.zeros(n_districts, dtype=int)
    treated[rng.choice(n_districts, n_treated, replace=False)] = 1

    d_fe = rng.normal(0, 0.6, n_districts)            # district level differences
    y_fe = np.cumsum(rng.normal(0.02, 0.02, len(years)))  # common shocks, all districts
    base = rng.normal(0, 1, n_districts)               # a baseline trait for covariates

    rows = []
    for i, d in enumerate(ids):
        for t, yr in enumerate(years):
            post = int(yr >= treat_year)
            # pretrend_gap lets you test the pre-trend check: treated districts drift apart before treat_year
            drift = pretrend_gap * (yr - treat_year) if (treated[i] and yr < treat_year) else 0.0
            effect = true_effect * treated[i] * post
            y = d_fe[i] + y_fe[t] + effect + drift + rng.normal(0, 0.15)
            rows.append((d, yr, treated[i], post, y, 0.5 * base[i] + rng.normal(0, 0.3)))
    df = pd.DataFrame(rows, columns=["district", "year", "treated", "post", "ln_outcome", "covariate"])
    df["treat_year"] = treat_year
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic/panel_synthetic.csv")
    ap.add_argument("--true-effect", type=float, default=0.08)
    ap.add_argument("--pretrend-gap", type=float, default=0.0)
    ap.add_argument("--treat-year", type=int, default=2015)
    a = ap.parse_args()
    df = make_panel(true_effect=a.true_effect, pretrend_gap=a.pretrend_gap, treat_year=a.treat_year)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(df)} rows, {df.district.nunique()} districts, treated share {df.groupby('district').treated.first().mean():.2f}")
