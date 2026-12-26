# district-did-event-study

A difference-in-differences and event-study workflow for studying a regional infrastructure programme (CPEC is the kind of case I had in mind), written so it can be rerun end to end. **It ships with fake data only.** Nothing in this repo says anything about the real effects of CPEC.

I built it as a worked example of how I set up a district-level DiD: the model, the checks that should come before anyone trusts it, and a permutation test that doesn't lean on asymptotics. To use it on a real project, swap in your own panel with the same columns.

## What it does

Given a district-year panel with a fixed treated/comparison split and a treatment year:

1. **Two-way fixed effects DiD**, district and year effects, standard errors clustered by district.
2. **Event study**, one coefficient per year relative to the year before treatment.
3. **Pre-trend test**, a joint Wald test that all pre-treatment event-study coefficients are zero.
4. **Placebo test**, treatment moved four years earlier, using pre-treatment years only.
5. **Permutation test**, the treated label is reshuffled across districts 499 times.

## Run it

```bash
pip install -r requirements.txt
python src/make_synthetic_data.py
python src/did_analysis.py --data data/synthetic/panel_synthetic.csv --out results
```

The analysis takes under a minute on a laptop. Outputs land in `results/`: tables `T1`-`T5` as CSV and two figures.

## Input format

| column | meaning |
|---|---|
| `district` | unit id |
| `year` | calendar year |
| `treated` | 1 if the district is in the treated group (constant within district) |
| `ln_outcome` | outcome in logs |
| `covariate` | optional control, not used in the baseline model |
| `treat_year` | first treatment year (same value on every row) |

## What the fake-data run shows

The generator plants a true effect of 0.08 in log points. The estimate comes back near that, the pre-trend and placebo tests do not reject, and the event study is flat before 2015. That is the point: it checks the code recovers a known answer. `make_synthetic_data.py --pretrend-gap 0.03` builds a panel where treated districts drift apart before treatment, and the pre-trend and placebo tests do flag it.

Numbers from the committed run are in `results/run_log.txt`. They describe simulated data and have no empirical meaning.

## Limits

- Single treatment date. If districts are treated at different times, plain TWFE can be biased; a staggered-adoption estimator (Callaway-Sant'Anna, Sun-Abraham) would be the next step.
- No covariates in the baseline, and no spatial spillovers between neighbouring districts.
- With a real CPEC study, the harder problem is the treatment definition and the choice of comparison districts, which this repo does not solve.

## Licence

MIT. See `LICENSE`.
