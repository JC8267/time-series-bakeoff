# Forecasting and Counterfactual Model Usage Plan

Last updated 2026-12-17. Production point models remain unchanged.

## Conditional bias corrections

The bias runner below also tests three separate rules against the same
calendar forecasts. Persistence applies half of the 84-day sales gap only
when the 28-, 56- and 84-day gaps have the same nonzero sign. Magnitude
requires an absolute 84-day gap of at least 5%. Decay starts at half the
gap on day one and halves every 84 days. Its reported adjustment is weighted
by forecast sales. The threshold and half-life were fixed before scoring.

| Total WAPE | Origins | Calendar | Half gap | Persistence | Magnitude | Decay |
|---|---:|---:|---:|---:|---:|---:|
| 28 days | 40 | 7.48% | 4.56% | 4.58% | 4.58% | 4.83% |
| 91 days | 35 | 6.51% | 3.55% | 3.49% | 3.46% | 4.29% |
| 180 days | 29 | 4.53% | 2.21% | 2.20% | 1.99% | 3.08% |
| 365 days | 15 | 0.97% | 2.49% | 2.37% | 2.00% | 1.06% |

Both gates activated on every 2024 origin. The magnitude rule activated
on 13 of 29 matched 180-day origins and improved 11, including all nine
in 2024. It stayed off on every mature 2026 origin. See
`origins_2025_2026.csv` for the more recent comparison. Decay reduced
180-day WAPE from 1.38% to 1.28% there, but increased it from 1.23% to
1.39% on 2026 origins alone. Keep the rules as challengers. At December 14
both gates would cut forecasts by 2.94%. No intervals were recalibrated.

The local sales-only sensitivity check in `extended_check.py` removes the
eight-window training minimum. With 2018 history it covers 88–100 origins
per horizon including pandemic exposure. No correction beat calendar at
180 or 365 days in this full sample. Restricting to forecasts ending before
2020 or issued from May 2023 onward protects the prior-year feature windows.
Magnitude won at 180 and 365 days there. The annual ranking depends on
which periods are included. See `extended.csv` and `extended_clean.csv`.

## Predicting sustained forecast bias

Run `python run_bias_backtest.py` on the December daily and channel extracts.
See `outputs_bias_backtest_20261217/`. The full signals begin in 2022.
For each horizon, predict actual total divided by calendar forecast total
minus one and scale the whole daily path. Use only prior windows completed
by the cutoff, starting with eight, then expand every 28 days. Inputs are
28-, 56- and 84-day growth in sales against calendar replay, plus units,
grouped order counts, sales per unit and Store minus Online growth against
lag 364. The grouped order proxy can double count across groups. Ridge
uses no intercept and a fixed penalty of 0.01 times training rows on
fractional growth. The simple rule applies half the 84-day sales gap.

| Horizon | Origins | Calendar total WAPE | Half gap | Sales ridge | All signals |
|---|---:|---:|---:|---:|---:|
| 28 days | 40 | 7.48% | 4.56% | 3.88% | 3.16% |
| 91 days | 35 | 6.51% | 3.55% | 3.31% | 3.68% |
| 180 days | 29 | 4.53% | 2.21% | 3.12% | 4.25% |
| 365 days | 15 | 0.97% | 2.49% | 1.99% | 4.68% |

The 180-day calendar overforecast averaged +11.62% of actual sales across
nine 2024 origins, then −0.32% in 2025 and +0.52% in 2026. All net gains
from the half-gap adjustment at this horizon came from 2024. On 2025–26
origins it raised 180-day WAPE from 1.38% to 1.72%, while reducing 28-day
WAPE from 2.77% to 2.48% and 91-day from 1.85% to 1.64%. Keep the short
half-gap correction as a challenger. Retain unadjusted long-horizon totals.
These overlapping windows use a revised data vintage. No 2026 annual
origin has matured. The candidate file contains point estimates only.

## Cumulative sales simulation

### Two-component comparison

The same runner also draws one historical percentage error for the full
horizon and independently resamples seven-day blocks of short-term errors.
Before sampling, subtract each path's total percentage error times each
day's forecast from that day's sales error. Normalize by the path forecast
total and recenter the sampled noise to remove edge weighting. Add the
sampled percentage error and apply the usual adaptive scale. The path total
is a proxy for sustained bias and can include temporary shocks, so the
simulation may overstate uncertainty. Independence is an assumption.

Pandemic-filtered results below compare `two_component_centered` with
`calendar_adaptive`. Negative score changes indicate improvement.

| Total | Origins | Adaptive 95% coverage | Two-component 95% coverage | 80% score change | 95% score change |
|---|---:|---:|---:|---:|---:|
| 28 days | 50 | 84.0% | 92.0% | −2.3% | −13.3% |
| 91 days | 40 | 82.5% | 85.0% | −0.6% | −15.5% |
| 180 days | 31 | 87.1% | 93.5% | −1.4% | −6.9% |
| 365 days | 17 | 100% | 100% | +2.5% | +6.7% |

At 180 days normalized 95% width rose from 22.7% to 24.8%. Only four
origins improved on score. Removing the largest gain (February 28, 2024)
reduces the pooled improvement to 0.8%. On the 23 matched origins the
centered 7-day bootstrap and two-component model both covered 22 totals,
with 14.2% worse score for the latter. Including pandemic exposure,
two-component coverage fell to 71.6% across 88 origins. Keep the centered
version for prospective comparison at 28–180 days. The signed version
covered only 14/31 filtered 180-day totals at 95%.

### Historical paths and block bootstrap

Run `python run_cumulative_simulation.py` after the calendar interval study.
Local results in `outputs_cumulative_simulation_20261217/` measure one sales
total per forecast, using the same calendar point forecasts, adaptive factor
and four to eight completed paths. Divide daily actual minus forecast by
each historical path's total forecast. Sum these contributions over each
intact path or concatenate random contiguous blocks sampled with replacement
within paths. The final partial block is sampled at its required length.
Each bootstrap uses 10,000 draws seeded by 20261217 plus block length.

Signed bands use empirical tail quantiles. Centered bands use quantiles of
absolute simulated total errors around the point estimate. Centered whole
paths reproduce `calendar_adaptive` exactly. The runner checks the prior
180- and 365-day metrics. Simulations preserve dependence within each block
but can break persistent errors at block boundaries.

| Matched totals | Origins | Whole path 95% coverage | Centered 7-day 95% coverage | 7-day score change at 80% | At 95% |
|---|---:|---:|---:|---:|---:|
| 28 days | 34 | 91.2% | 91.2% | −2.4% | +5.7% |
| 91 days | 29 | 93.1% | 93.1% | −5.3% | −12.5% |
| 180 days | 23 | 91.3% | 95.7% | −10.0% | −13.2% |
| 365 days | 9 | 100% | 100% | −9.0% | −7.4% |

Lower scores are better. The 180-day improvement was one additional hit.
In `clean.csv` the extended grid excludes forecasts ending in 2020 or
later unless their earliest calibration origin is January 31, 2023 or later.
There the 7-day bootstrap covered 26/31 at 95% versus 27/31 for whole paths
and 28/31 for 84-day blocks. Whole paths scored best of those three.
Across all 88 extended 180-day origins even the 84-day version covered only
70.5%. Signed whole paths missed all nine matched annual totals. The rolling
windows overlap heavily and resampling does not add independent observations.
Keep cumulative intervals diagnostic. Use `candidate_totals.csv` to compare
the December candidates prospectively.

## Calendar-aware daily adaptive intervals

Run `python run_calendar_intervals.py` using the inputs below and the original
interval study summary. See `outputs_calendar_intervals_20261217/`. The
`calendar_adaptive` method uses the combined calendar model for the point
forecast, the latest four to eight complete calibration paths, and the
trailing 84-day replay. The scaling formula and lead blocks stay fixed.
`adaptive` reproduces the December lag-364 study. `calendar_recent8` omits
adaptive scaling. In `candidate_intervals.csv` filter by method and target
(`step` for individual dates or `total` for cumulative sales).

Matched daily comparisons against lag-364 adaptive intervals from `matched.csv`
use the original eligible origins. Negative score changes are improvements.

| Horizon | Origins | 80% coverage | 95% coverage | 95% width change | 80% score change | 95% score change |
|---|---:|---:|---:|---:|---:|---:|
| 28 days | 34 | 81.3% | 94.4% | −12.0% | −12.5% | −22.3% |
| 91 days | 29 | 84.3% | 94.6% | −11.8% | −14.9% | −23.9% |
| 180 days | 23 | 86.1% | 95.0% | −11.5% | −13.4% | −22.1% |
| 365 days | 9 | 86.1% | 93.8% | −15.0% | −13.6% | −23.4% |

The calendar adjustment accounts for most of the 2026 improvement. On
2026 origins the unscaled calendar bands scored better at 95% for all
three mature horizons. Across the extended history including pandemic
exposure, calendar adaptive 95% coverage ranged from 88.5% to 92.7%.
The 2026 holiday errors informed the model design and long windows overlap.
Keep both calendar variants as daily challengers.

Calibrate totals separately. Matched 95% coverage for 180-day totals fell
from 22/23 to 21/23, including 4/6 covered on 2026 origins. Both methods
covered 9/9 annual totals. Keep production settings unchanged.

## Calendar-aware seasonal naive backtest

Run `python run_calendar_backtest.py` with the two December sales extracts
and the saved December validation grids. Outputs are local in
`outputs_calendar_backtest_20261217/`. The script checks every saved baseline
forecast and actual to within one cent.

The `moving` rule swaps the two Wednesday-ending weeks when the lag projects
Easter, Memorial Day, Labor Day or Thanksgiving into a different week. The
Thanksgiving week includes Black Friday and Cyber Monday. The `fixed` rule
transfers the prior year's July 4, Christmas and New Year's Day deviation
from the mean of the same weekday two weeks before and after. It removes the
effect from the displaced date and clips negative forecasts to zero.
`calendar` combines both rules. Missing references at issuance default to the
usual daily lag 364 or weekly reaggregated lag 365. The older holiday-anchor
experiment below used a different mapping.

The first year (2018) supplies lag history. Non-overlapping blocks of up to
four weeks cover 2,905 days from January 1, 2019 through December 14, 2026
and 414 complete weeks ending January 9, 2019 through December 9, 2026.
Results are pooled WAPE. The clean sample omits January 2020 through January
2023 to cover 2020–21 sales, lag references and a buffer for fixed holidays.

| Sample | Daily baseline | Daily calendar | Weekly baseline | Weekly calendar |
|---|---:|---:|---:|---:|
| All | 14.47% | 13.88% | 11.26% | 11.24% |
| Clean | 10.27% | 9.55% | 7.69% | 7.65% |
| Clean before 2026 | 10.96% | 10.27% | 8.36% | 8.51% |
| 2026 to cutoff | 7.31% | 6.45% | 4.72% | 3.87% |

Full-sample signed bias (forecast minus actual) was about +0.52% to +0.53%
across both grains and models. Calendar reduced daily WAPE in all eight
years. Weekly WAPE improved in two years, tied in three and worsened in
three. The 2026 Labor Day miss motivated this study, so 2026 is retrospective.

Across 91–103 rolling origins per horizon spaced 28 days apart, mean daily
fold WAPE improved at every horizon. Weekly 26- and 52-week WAPE worsened
slightly. Overlapping folds repeat the same events. See `all_horizons.csv`,
`clean_horizons.csv` and `frozen_horizons.csv` for the extended, filtered
and original December grids. Prioritize the daily challenger for prospective
validation and recalibrate its intervals before promotion. Keep weekly lag 365.

## Adaptive interval calibration

Run the December study below and filter `candidate_intervals.csv` to
`method=adaptive`. At each cutoff, compute absolute errors summed over
the trailing 84 days or 12 complete weeks, divided by summed forecasts.
Use the same seasonal lags and weekly aggregation as the point forecasts.
Compare that rate with the corresponding rate over the completed `recent8`
paths. Multiply each half-width by the average of 1 and the rate ratio
before clipping at zero. The same factor adjusts separately calibrated
terminal totals. A zero historical error rate leaves widths unchanged.

| Horizon | 80% coverage | 95% coverage | 80% score change vs recent8 | 95% score change vs recent8 |
|---|---:|---:|---:|---:|
| 28 days | 81.0% | 94.1% | −2.0% | −1.4% |
| 91 days | 83.6% | 93.8% | −2.8% | −3.2% |
| 180 days | 86.4% | 94.5% | −4.3% | −3.6% |
| 365 days | 86.3% | 94.3% | −13.2% | −6.5% |
| 4 weeks | 83.8% | 94.1% | −3.0% | −1.3% |
| 12 weeks | 82.2% | 92.5% | −5.0% | −2.9% |
| 26 weeks | 86.5% | 96.2% | −11.4% | −11.2% |
| 52 weeks | 89.0% | 93.5% | −22.4% | −16.2% |

Keep adaptive bands as a challenger. Lower scores on the full sample did
not consistently carry over to 2026 origins. At 95%, scores worsened on
five of six available horizons. The 12-week band covered only 87.0%.
The 180-day total covered just four of six at 80% and five of six at 95%.
Neither annual horizon has mature 2026 origins. Compare the frozen December
bands with incoming actuals before changing production.

## December interval history study

Run `python run_interval_study.py` against the December refresh and local
`outputs_interval_study_20261215/history.csv`. The accompanying `history.sql`
pulls daily US HFO sales from 2018 through January 2022. All 31 overlap dates
matched exactly. The refresh supplies 2022 onward. The study extends the same
28-day origin grids backward using one lag year and checks reconstructed
forecasts and actuals against the saved grids. All comparisons below use the
same evaluation origins as the December baseline below.

Keep `recent8` as a challenger. It uses up to eight completed windows, with
four required. Within successive 28-day or four-week lead blocks, divide
absolute errors by each block's mean forecast. Scale the pooled 80th and
95th percentiles by the new block mean to form symmetric bands around the
unchanged forecast. For totals, use absolute relative errors of whole paths.

| Horizon | Challenger 80% coverage | Challenger 95% coverage | 80% score change vs baseline |
|---|---:|---:|---:|
| 28 days | 80.7% | 94.9% | +7% |
| 91 days | 85.0% | 94.0% | −7% |
| 180 days | 87.7% | 95.5% | −19% |
| 365 days | 90.7% | 97.0% | −16% |
| 4 weeks | 80.1% | 95.6% | +12% |
| 12 weeks | 82.2% | 93.6% | −5% |
| 26 weeks | 89.7% | 97.4% | −37% |
| 52 weeks | 93.3% | 97.5% | −27% |

In `summary.csv`, width and interval score are normalized by summed actuals.
Score adds twice the distance outside the band divided by the nominal miss
rate to width. Lower is better. The pooled symmetric additive control
(`symmetric`) scored worse at 80% than `recent8` across all eight horizons.
Using all available paths (`full`) inflated 95% widths by 2.5–3.5 times
relative to dropping paths with any target or lag date in 2020–21 (`clean`).
At 365 days and 52 weeks no complete pre-pandemic path fit the grid.
There `clean` and using only sales from 2022 onward (`post2021`) coincide.

For terminal totals, `recent8` covered 21/23 at 180 days and 9/9 at 365 days
at 80%. Normalized widths rose from 4.5% to 18.8% and 5.1% to 24.5%.
These overlapping origins offer little independent evidence. In the
`origins_2026.csv` subset, 26-week marginal coverage fell to 68.5% at 80%,
and neither annual horizon had a completed forecast issued in 2026.
Score the frozen `candidate_intervals.csv` as new actuals arrive before
changing defaults. All study files remain local.

## December refresh and interval correction

Use the local `outputs_refresh_20261215/` packages for the December refresh.
Daily sales run through December 14 and complete Wednesday-ending weeks through
December 9. See [DATA.md](DATA.md) for scope. The August and earlier runs below
are historical. The corrected results supersede earlier marginal interval coverage
and interval-mode comparisons, including the June and July sweeps.

Only complete windows ending by each forecast origin enter calibration. The
global method uses up to eight such windows, with four required in backtests.
Point metrics use the last five rolling folds. Coverage uses all eligible
origins and measures individual days or weeks. Longer windows overlap heavily.

| Horizon | Mean WAPE | Signed bias | Coverage origins | 80% coverage | 95% coverage |
|---|---:|---:|---:|---:|---:|
| 28 days | 8.98% | +3.52% | 34 | 73.5% | 93.3% |
| 91 days | 7.95% | +2.44% | 29 | 67.3% | 92.6% |
| 180 days | 7.23% | +0.79% | 23 | 60.0% | 93.2% |
| 365 days | 7.18% | −0.21% | 9 | 63.6% | 95.8% |
| 4 weeks | 6.31% | +3.35% | 34 | 66.9% | 88.2% |
| 12 weeks | 5.82% | +2.18% | 30 | 56.9% | 84.7% |
| 26 weeks | 4.07% | +0.04% | 22 | 46.5% | 81.8% |
| 52 weeks | 4.24% | −0.33% | 10 | 48.5% | 84.4% |

Treat bands as diagnostic. The separate cumulative relative method using the
latest eight paths covered only 4/23 terminal 180-day totals at 80% and 5/23 at
95%. Both bands missed all nine 365-day totals. Avoid summing daily endpoints.
The frozen 75/25 naive/TimesFM blend improved mean WAPE on three new 28-day
origins (9.20% to 8.38%, two wins) and one 91-day origin (8.83% to 8.33%).
These are retrospective grid results using the December data vintage.

This document describes which validated models and ensembles to use for different project types, and how to implement each workflow with the current bakeoff pipeline.

The active implementation handoff is [Active handoff — 2026-09-08](plan.md#active-handoff--2026-09-08).
Items 1-3 completed cumulative-interval leakage repair, refreshed challenger
evidence and the bounded TiRex-2/TabPFN-TS screen. Follow-on market/covariate
and structural ensembles remain planned. These experiments do not change the
validated production defaults below.

## Current Validated Winners

| Use case | Horizon | Recommended model | Why |
|---|---:|---|---|
| Short-term production forecast | 28 days | `seasonal_naive_lag_364` | Won 4 of 6 folds of the 2026-06-10 multi-fold validation (mean WAPE 0.0680 vs 0.0865 for Extra Trees, which failed badly on the December holiday window). `final_28d_extra_trees_opening_timesfm_pool` remains the opening-aware scenario model. |
| Medium-term production forecast | 91 days | `seasonal_naive_lag_364` | Won all 5 folds of the 2026-06-10 nested multi-fold validation (mean WAPE 0.0757 vs 0.0918 for the honestly refit convex stack). The earlier single-holdout stack win was contaminated by weight-fitting overlap. `final_91d_convex_stack_opening_timesfm_pool` is now a sensitivity/diagnostic model. |
| Long-horizon pure forecast benchmark | 180 days | `final_180d_seasonal_naive_benchmark` | Won all 5 folds of the 2026-06-10 multi-fold validation (mean WAPE 0.0638 vs 0.0879 for the nested stack). The stack's focused-run win was contaminated by a ~5-month weight-fitting overlap; the stack is now a sensitivity comparator. |
| Long-horizon pure forecast benchmark | 365 days | `final_365d_seasonal_naive_benchmark` | Won the single leak-free nested fold (WAPE 0.0568 vs 0.0806) and the 17-window sweep. The stack's focused-run win was contaminated by a ~11-month weight-fitting overlap; the stack is now a sensitivity comparator. |
| Long-horizon opening-sensitive forecast | 180 days | `final_180d_hist_gradient_boosting_opening_sensitive` | Opening-sensitive scenario model. It did not beat the seasonal/stack benchmarks on WAPE, so use it for counterfactual sensitivity, not pure accuracy claims. |
| Long-horizon opening-sensitive forecast | 365 days | `final_365d_hist_gradient_boosting_opening_sensitive` | Opening-sensitive scenario model. It did not beat the seasonal/stack benchmarks on WAPE, so use it for counterfactual sensitivity, not pure accuracy claims. |
| Weekly-grain forecast benchmark | 4, 12, 26, 52 weeks | `daily_reagg_seasonal_naive_lag_365` | Daily lag-365 forecasts summed into `W-WED` weeks beat native weekly `seasonal_naive_lag_52` at all four weekly horizons. Evidence is strongest at 4 and 12 weeks; 26 and 52 weeks remain overlapping-window reads. |

Latest rerun artifacts:

| Step | Output directory |
|---|---|
| Supporting phase-2 input | `outputs_opening_phase2_plus_timesfm` |
| 28/91 phase 1 | `outputs_opening_phase1_statsmodels_timesfm25_venv` |
| 28/91 foundation models | `outputs_opening_foundation_statsmodels_timesfm25_venv` |
| 28/91 phase 3 | `outputs_opening_phase3_statsmodels_timesfm25_venv` |
| 28/91 phase 4 | `outputs_opening_phase4_statsmodels_timesfm25_recalibrated_venv` |
| 28/91 phase 5 | `outputs_opening_phase5_statsmodels_timesfm25_recalibrated_venv` |
| 28/91 phase 6 | `outputs_opening_phase6_statsmodels_timesfm25_recalibrated_venv` |
| 180/365 focused validation | `outputs_opening_long_horizons_stats_chronos_venv` |
| 180/365 foundation models | `outputs_opening_foundation_long_stats_chronos_venv` |
| 180/365 phase 3 | `outputs_opening_phase3_long_stats_chronos_venv` |
| 180/365 phase 4 | `outputs_opening_phase4_long_stats_chronos_venv` |
| 180/365 phase 6 | `outputs_opening_phase6_long_stats_chronos_venv` |
| 91-day multi-fold nested validation | `outputs_multifold_91d_validation` (run_id `20260610T124857Z`; 4-opening original archived) |
| 28-day multi-fold nested validation | `outputs_multifold_28d_validation` (run_id `20260610T124426Z`; 4-opening original archived) |
| Opening lift event study | `outputs_opening_event_study` (`estimate_opening_lift_event_study.py`) |
| 180-day multi-fold nested validation | `outputs_multifold_180d_validation` (run_id `20260610T112337Z`) |
| 365-day multi-fold nested validation | `outputs_multifold_365d_validation` (run_id `20260610T113121Z`) |
| Daily seasonal trend/averaging pools | `outputs_multifold_28d_trend_seasonal_pool`, `outputs_multifold_91d_trend_seasonal_pool`, `outputs_multifold_180d_trend_seasonal_pool`, `outputs_multifold_365d_trend_seasonal_pool` |
| Daily 180d extended trend significance pool | `outputs_multifold_180d_trend_seasonal_extended_pool` |
| Weekly baseline bakeoff | `outputs_weekly_bakeoff_baselines_4_12_26_52` (weekly `W-WED`, horizons 4/12/26/52) |
| Weekly nested baseline pools | `outputs_weekly_multifold_4w_baseline_pool`, `outputs_weekly_multifold_12w_baseline_pool`, `outputs_weekly_multifold_26w_baseline_pool`, `outputs_weekly_multifold_52w_baseline_pool` |
| Weekly nested TimesFM pools | `outputs_weekly_multifold_4w_timesfm_pool`, `outputs_weekly_multifold_12w_timesfm_pool`, `outputs_weekly_multifold_26w_timesfm_pool`, `outputs_weekly_multifold_52w_timesfm_pool` |
| Weekly nested foundation pools | `outputs_weekly_multifold_4w_foundation_pool`, `outputs_weekly_multifold_12w_foundation_pool`, `outputs_weekly_multifold_26w_foundation_pool`, `outputs_weekly_multifold_52w_foundation_pool` |
| Weekly nested ML pools | `outputs_weekly_multifold_4w_ml_pool`, `outputs_weekly_multifold_12w_ml_pool`, `outputs_weekly_multifold_26w_ml_pool`, `outputs_weekly_multifold_52w_ml_pool` |
| Weekly nested daily-reaggregation pools | `outputs_weekly_multifold_4w_daily_reagg_pool`, `outputs_weekly_multifold_12w_daily_reagg_pool`, `outputs_weekly_multifold_26w_daily_reagg_pool`, `outputs_weekly_multifold_52w_daily_reagg_pool` |
| Weekly nested lag-365 foundation pools | `outputs_weekly_multifold_4w_daily_reagg_foundation_pool`, `outputs_weekly_multifold_12w_daily_reagg_foundation_pool`, `outputs_weekly_multifold_26w_daily_reagg_foundation_pool`, `outputs_weekly_multifold_52w_daily_reagg_foundation_pool` |
| Weekly seasonal trend/averaging pools | `outputs_weekly_multifold_4w_trend_seasonal_pool`, `outputs_weekly_multifold_12w_trend_seasonal_pool`, `outputs_weekly_multifold_26w_trend_seasonal_pool`, `outputs_weekly_multifold_52w_trend_seasonal_pool` |
| Weekly 26w extended trend significance pool | `outputs_weekly_multifold_26w_trend_seasonal_extended_pool` |
| Overlap-aware significance tests | `outputs_forecast_significance_tests` |
| Interval coverage backtest | `outputs_interval_coverage_backtest` |
| Leak-free cumulative long-horizon interval calibration | `outputs_cumulative_error_calibration_corrected_20260917` |
| Weekly production package | `outputs_weekly_production_forecast` |
| Holiday-anchor validation | `outputs_multifold_*d_holiday_anchor_pool`, `outputs_weekly_multifold_*w_holiday_anchor_pool`, `outputs_forecast_significance_tests_holiday_anchor` |
| Interval shrinkage sweeps | `outputs_interval_coverage_backtest_shrunken_k10`, `outputs_interval_coverage_backtest_shrunken_k30`, `outputs_interval_coverage_backtest_shrunken_k60`, `outputs_interval_coverage_backtest_global_w16`, `outputs_interval_coverage_backtest_global_all` |
| Residual covariate harness | `outputs_residual_covariate_model`, `outputs_forecast_significance_tests_residual_covariates` |
| Forecast monitor | `outputs_forecast_monitor` |
| 28/91 fixed naive/TimesFM holdout grids | `outputs_multifold_28d_aug2026_validation`, `outputs_multifold_91d_aug2026_validation` |
| Fixed naive/TimesFM challenger scorecard | `outputs_naive_timesfm_challenger_aug2026` |
| Reproduced fixed naive/TimesFM scorecard | `outputs_naive_timesfm_challenger_sep2026` (run_id `20260917T143946Z`) |
| Refreshed weekly 26w exact trend/seasonal pool | `outputs_weekly_multifold_26w_trend_seasonal_refresh_sep2026` (run_id `20260917T143838Z`) |
| TimesFM 3 one-fold exploratory screen | `outputs_multifold_*d_timesfm3_aug2026_test` |
| TiRex-2 registered 28/91-day screen | `outputs_new_model_screen_sep2026` (run_id `20260921T143751Z`) |
| TabPFN-TS registered 28/91-day screen | `outputs_new_model_screen_tabpfn_sep2026` (run_id `20260921T155428Z`) |
| Google TabFM registered 28-day screen | `outputs_new_model_screen_tabfm_sep2026` (run_id `20260921T202918Z`) |
| Google TabFM registered 91-day extension | `outputs_new_model_screen_tabfm_91d_sep2026` (run_id `20260921T204255Z`) |
| NeuralProphet registered 28/91-day screen and frozen ensembles | `outputs_neuralprophet_screen_sep2026` (run_id `20260925T140644Z`) |
| NeuralProphet registered two-window 365-day check | `outputs_neuralprophet_365d_sep2026` (run_id `20260925T141945Z`) |
| Refreshed 28/91 production + diagnostic package | `outputs_production_forecast_aug2026` |
| Realized 2026-04-01 forecast adjudication | `outputs_forecast_monitor_aug2026` |
| Rejected daily lag-364/lag-365 calendar blend | `outputs_multifold_*d_calendar_blend_pool`, `outputs_forecast_significance_tests_calendar_blend` |

Artifact notes:

- `outputs_cumulative_error_calibration_corrected_20260917` supersedes `outputs_cumulative_error_calibration` for cumulative-interval coverage claims; the old directory is retained only for provenance. The corrected calibration admits a same-step residual only once its `ds` is on or before the evaluated origin, then applies the recent-8/all-prior window and minimum-count rule. At 180 days, all four method/window variants had 0.000 terminal 80% and 95% coverage across 13 eligible origins; mean terminal 80% widths were 5.1%-8.9% of cumulative actuals and 95% widths were 6.1%-10.3%. At 365 days, no terminal origin had the required four observable prior residuals, so no terminal coverage claim is available. The local summary artifact reports coverage and width at every supported step (1-180 for 180d and 1-364 for 365d). Overlapping origins and the small eligible sample make these results diagnostic only.
- The phase 4/5/6 rows above point to the TimesFM interval-fix reruns. They supersede `outputs_opening_phase4_statsmodels_timesfm25_venv`, `outputs_opening_phase5_statsmodels_timesfm25_venv`, and `outputs_opening_phase6_statsmodels_timesfm25_venv`, where standalone `timesfm_2_5` was missing from phase-4 interval calibration and got zero-width 91-day intervals. Point forecasts/WAPE are identical between the two; only standalone TimesFM interval metrics changed (91-day coverage_80 0.000 → 0.857, coverage_95 0.000 → 0.945).
- Older and scratch output directories were moved to `archive/run_outputs_2026-06-01/` during cleanup. The table above lists the retained root-level artifacts.

Latest key validation metrics:

| Horizon | Candidate | WAPE | Bias | Validation folds |
|---:|---|---:|---:|---:|
| 28 | `seasonal_naive_lag_364` | 0.0680 | 0.0025 | 6 non-overlapping folds (2026-06-10) |
| 28 | `sklearn_extra_trees` | 0.0892 | -0.0292 | 6 non-overlapping folds (2026-06-10, 10-opening rerun) |
| 28 | `sklearn_extra_trees` | 0.0314 | 0.0020 | 1 final holdout (clean but unrepresentative; matches the best of the 6 folds) |
| 28 | `phase5_ridge_stack` | 0.0327 | -0.0164 | 1 final holdout (contaminated; see caveat) |
| 91 | `seasonal_naive_lag_364` | 0.0757 | -0.0024 | 5 nested rolling folds (2026-06-10) |
| 91 | `nested_convex_stack` | 0.0903 | -0.0011 | 5 nested rolling folds (2026-06-10, 10-opening rerun) |
| 91 | `phase5_convex_stack` | 0.0507 | -0.0116 | 1 final holdout (contaminated; see caveat) |
| 91 | `phase5_ridge_stack` | 0.0522 | -0.0216 | 1 final holdout (contaminated; see caveat) |
| 180 | `seasonal_naive_lag_364` | 0.0638 | -0.0096 | 5 nested rolling folds (2026-06-10) |
| 180 | `nested_convex_stack` | 0.0879 | -0.0210 | 5 nested rolling folds (2026-06-10) |
| 180 | `phase3_heldout_cutoffs_inverse_wape` | 0.0645 | 0.0049 | 3 rolling cutoffs (contaminated; see caveat) |
| 365 | `seasonal_naive_lag_364` | 0.0568 | 0.0001 | 1 nested fold (2026-06-10) |
| 365 | `nested_convex_stack` | 0.0806 | -0.0415 | 1 nested fold (2026-06-10) |
| 365 | `phase3_heldout_cutoffs_convex_stack` | 0.0563 | -0.0080 | 3 rolling cutoffs (contaminated; see caveat) |

Challenger evidence scorecard refreshed 2026-09-17:

| Evidence stage | Horizon | Origins / availability | Windows (effective approx.) | Incumbent WAPE | Challenger WAPE | Wins | Verdict |
|---|---:|---|---:|---:|---:|---:|---|
| Confirmation | 28d | 2026-04-11 to 2026-08-01 | 5 (5.00) | 0.05822 | 0.05646 | 3/5 | Supportive but inconsistent; keep the frozen 75/25 blend diagnostic |
| Confirmation | 91d | 2026-04-04 to 2026-05-30 | 3 (1.62) | 0.06270 | 0.06095 | 3/3 | Supportive but highly overlapping; keep diagnostic |
| Confirmation | 180d / 365d | No post-registration windows complete | 0 | — | — | — | Awaiting evidence; do not extrapolate the 28/91 verdict |
| Exploration | 26w | 2024-09-11 to 2025-09-10 | 14 (3.00) | 0.05205 | 0.05065 | 12/14 | Exploratory edge; HAC p=0.017, block CI below zero |
| Confirmation | 26w | 2025-10-08 to 2026-02-25 | 6 (1.77) | 0.03511 | 0.03658 | 2/6 | Failed confirmation; mean difference +0.00147, worst loss +0.00478 |
| Production | Daily 28/91/180/365 | Current package | — | `seasonal_naive_lag_364` | Diagnostics only | — | No change |
| Production | Weekly 26w | Current package | — | `daily_reagg_seasonal_naive_lag_365` | Diagnostic row only | — | No change |

New-model screen completed 2026-09-21:

| Horizon | Candidate | Mean WAPE | Mean bias | Wins vs naive | Verdict |
|---:|---|---:|---:|---:|---|
| 28d | `tirex_2` | 0.07693 | -0.01411 | 1/6 | Reject standalone |
| 28d | `blend_snl75_tirex25` | 0.05852 | -0.00998 | 3/6 | Reject; worse than frozen naive/TimesFM blend at 0.05685 |
| 91d | `tirex_2` | 0.09202 | -0.01008 | 0/8 | Reject standalone |
| 91d | `blend_snl75_tirex25` | 0.06256 | -0.00697 | 7/8 | Reject; worse than frozen naive/TimesFM blend at 0.06084 |
| 28d | `tabpfn_ts_3_5` | 0.05656 | -0.01506 | 4/6 | Reject standalone |
| 28d | `blend_snl75_tabpfn25` | 0.05671 | -0.01022 | 4/6 | Frozen reject solely on bias guardrail; WAPE winner and promising fresh-confirmation candidate |
| 91d | `tabpfn_ts_3_5` | 0.06842 | 0.00175 | 3/8 | Reject standalone |
| 91d | `blend_snl75_tabpfn25` | 0.06146 | -0.00401 | 8/8 | Reject; worse than frozen naive/TimesFM blend at 0.06084 |
| 28d | `google_tabfm_1_0_0` | 0.06827 | 0.01791 | 2/6 | Reject standalone |
| 28d | `blend_snl75_google_tabfm25` | 0.05765 | -0.00198 | 3/6 | Reject; beats naive and has best median/bias, but trails TimesFM blend and has larger worst loss |
| 91d | `google_tabfm_1_0_0` | 0.09636 | 0.03403 | 1/8 | Reject standalone |
| 91d | `blend_snl75_google_tabfm25` | 0.06489 | 0.00406 | 6/8 | Reject; effectively ties naive but trails TimesFM blend at 0.06084 and has larger worst loss |

These are historical exploratory windows from the frozen August data snapshot,
not fresh confirmation. TiRex-2 used checkpoint
`NX-AI/TiRex-2@05e5b26db52bfb256f1ae1bdf785589850482de3` in an isolated CPU
environment. Torch 2.8 required `triton-windows==3.4.0.post21`; no production
environment changed. TabPFN-TS used the pinned local TabPFN-3.5 checkpoint in
an isolated CUDA environment after the research terms were accepted; cloud mode
was not used. Its fixed blend failed the pre-registered gate at both horizons.
At 28d it nevertheless beat both WAPE comparators and missed only the absolute-
bias guardrail by 0.161 percentage points versus naive; preserve the frozen
verdict but treat it as a promising candidate for pre-registered fresh confirmation.
The non-commercial weights remain ineligible for business production without a
separate commercial license.

Google TabFM used the separately registered direct feature recipe in
`tabfm_screen_registration.json`, local checkpoint revision
`77cb9cc1b4fd3a9c77fbb9552c218200bb4dab83`, and the existing isolated CUDA
environment. Its blend improved mean WAPE versus naive and had the best median
and bias, but failed both the TimesFM mean-WAPE comparison and the registered
worst-window-loss guardrail. Keep it only for error-diversity analysis; do not
advance it to fresh confirmation or production. The requested 91-day extension
strengthened that verdict: the blend's 0.064886 WAPE was only 0.000011 better
than naive and materially worse than the 0.060840 TimesFM blend, while its
worst-window loss versus naive was 0.00723. Its weights are non-commercial.

The registered NeuralProphet screen completed 2026-09-25 on the same historical 28/91-day windows (`outputs_neuralprophet_screen_sep2026`). Standalone trend/seasonal NeuralProphet scored mean WAPE 0.07582/0.10664, and its 91-lag AR variant scored 0.12534/0.15595, at 28/91 days respectively. The fixed 75/25 naive/trend blend narrowly cleared the exploratory 28d gate: WAPE 0.05618 versus 0.05685 for the frozen naive/TimesFM blend, with smaller absolute bias and worst-window loss; retain it only for fresh confirmation. Its 91d WAPE was 0.06360 versus 0.06084 for naive/TimesFM. The additional frozen three-member naive/TimesFM/trend blend scored 0.05629 at 28d, also only diagnostic; all AR and 91d blends were rejected. Production defaults remain seasonal naive.

The requested 365d extension reused the same recipes on two approximately non-overlapping windows (`outputs_neuralprophet_365d_sep2026`). Mean WAPE was 0.08518 for seasonal naive, 0.07551 for the frozen naive/TimesFM blend, 0.12407 for standalone NeuralProphet trend and 0.23844 for standalone AR. Fixed 75/25 naive/NeuralProphet blends scored 0.08155 (trend) and 0.09409 (AR), both worse than naive/TimesFM. The trend standalone won the older window but failed the latest (0.15814 versus 0.06184 naive); AR lost both. This is evidence against these aggregate daily-sales recipes for annual forecasting, not a verdict on a differently configured team tool. Production defaults remain unchanged.

The daily source snapshot remains `latest_sls_aug.csv` through 2026-08-29 with SHA-256 `7639a348c80c4068cbebea18464a040525907121480102be0189bb3edd47399e`; rerunning the exact scorecard therefore adds no newer daily windows. The weekly refresh used the exact six-member pool recorded in `outputs_weekly_multifold_26w_trend_seasonal_pool/manifest.json`, no degraded models and no filled dates.

Seasonal trend/averaging experiment added 2026-06-25:

- Added level-scaled seasonal naive (`seasonal_naive_scaled_lag_*`) and recency-weighted multi-year seasonal average (`seasonal_average_lag_*`) candidates at daily and weekly grains.
- Standalone scaled and multi-year candidates did not beat the current daily or weekly champions. The 4-week/full scaling was especially volatile; the 8-week damped scaling was closer but still worse than the simple seasonal champion.
- Daily seasonal-only `nested_inverse_wape_stack` is worth tracking as a challenger at 91 and 180 days: 91d mean WAPE 0.0748 vs 0.0757 for `seasonal_naive_lag_364` (3/5 wins), and 180d mean WAPE 0.0611 vs 0.0638 (4/5 wins). Keep `seasonal_naive_lag_364` as production because the 91d gain is tiny, 91/180 folds overlap, and production packaging is still benchmark-first.
- Weekly `pool_median` of the lag-365 reaggregation and seasonal trend variants barely edged standalone lag-365 at 26w (0.0348 vs 0.0352, 3/5 wins) and 52w (0.03469 vs 0.03471, 1/2 wins). Treat this as a long-horizon sensitivity read, not a default change, because those folds are heavily overlapping and the improvement is within noise. At 4w and 12w, standalone `daily_reagg_seasonal_naive_lag_365` remains best.
- The fixed 26w pool failed its September confirmation refresh: `pool_median` WAPE 0.03658 vs 0.03511 for standalone lag-365 across six newly matured windows, winning 2/6. Keep lag-365 as production and the packaged pool median as a diagnostic row only.

Overlap-aware significance tests added 2026-06-25:

- Method: paired fold-window WAPE differences, Newey-West/HAC standard error with lag tied to the horizon/step overlap, and circular moving-block bootstrap with block length `ceil(horizon / grid_step)`. See `run_forecast_significance_tests.py` and `outputs_forecast_significance_tests`.
- Daily 180d `nested_inverse_wape_stack` vs `seasonal_naive_lag_364`: 14 extended nested windows, 11/14 wins, mean WAPE diff -0.00536, HAC p=0.147, block-bootstrap 95% CI [-0.01073, +0.00001]. Directionally useful, not statistically confirmed.
- Weekly 26w `pool_median` vs `daily_reagg_seasonal_naive_lag_365`: 14 extended nested windows, 12/14 wins, mean WAPE diff -0.00140, HAC p=0.017, block-bootstrap 95% CI [-0.00212, -0.00067]. This is the first overlap-adjusted evidence for a real weekly challenger, but the absolute gain is small and currently only validated at 26w.
- Weekly 26w `pool_median` vs native `seasonal_naive_lag_52`: 14/14 wins, mean WAPE diff -0.00294, HAC p=0.00046. Keep native weekly seasonal naive as benchmark only.

Interval coverage backtest added 2026-06-25:

- `run_interval_coverage_backtest.py` emulates production residual-quantile intervals using only prior cutoffs. Daily and weekly production scripts now support `--interval-mode global|segment`; default is `global` because global intervals had better overall coverage in backtest.
- Daily global interval coverage for `seasonal_naive_lag_364`: 80% coverage ranged 0.759-0.805 and 95% coverage ranged 0.941-0.962 across 28/91/180/365d. Segment conditioning improved daily holiday coverage at 180d (80% 0.654 -> 0.784; 95% 0.864 -> 0.941) but narrowed bands and reduced total 80% coverage at shorter horizons.
- Weekly global interval coverage for `daily_reagg_seasonal_naive_lag_365`: 80% coverage ranged 0.680-0.771 and 95% coverage ranged 0.880-0.959 across 4/12/26/52w. Segment conditioning badly undercovered 4w holiday rows (95% 0.471), so keep global weekly intervals as the default and use segment coverage as a diagnostic.

2026-07-02 validation updates:

- Holiday-anchor-aware seasonal naive is rejected. Daily 180d was directionally better (mean WAPE diff -0.0024) but not significant (HAC p=0.409; block CI crossed zero); 28d/91d/365d lost. Weekly holiday-anchor reaggregation lost to `daily_reagg_seasonal_naive_lag_365` at all four horizons, with mean WAPE losses of about +0.0022 to +0.0025. Segment summaries show holiday-week gains offset by larger rest-week degradation.
- Interval `shrunken` mode is implemented for backtests and production packagers, but not adopted as default. k=10/30/60 did not meet weekly coverage gates, and wider global calibration windows reduced 80% weekly coverage. Keep `--interval-mode global --interval-windows 8`.
- `run_weekly_production_forecast.py` emits `challenger_26w_pool_median_trend_seasonal` with intervals. Its first refresh failed confirmation; retain it only as a diagnostic row.
- `run_forecast_monitor.py` appends relative-only realized WAPE, bias pct, interval coverage, final-vs-challenger verdicts, and CUSUM alarm state. The current local sales file ends at 2026-04-01, so the 2026-04-01-cutoff forecast package has no realized future rows yet.
- `run_residual_covariate_model.py` scored `residual_ridge_f1` and `residual_ridge_f1f2` across all daily and weekly horizons. Both are rejected: every mean WAPE diff versus the champion was positive, from +0.041 at daily 28d for F1F2 to +0.143 at weekly 52w for F1F2. The harness remains useful for future known-ahead promo covariates.

2026-07-09 validation and data-quality updates:

- A pre-registered fixed 50/50 daily blend of `seasonal_naive_lag_364` and `seasonal_naive_lag_365` was rejected. In the exact two-member pool, `pool_median` won 0/14 extended windows at 28/91/180 days and 0/1 at 365 days; mean WAPE losses versus lag 364 were +0.0720/+0.0685/+0.0620/+0.0719. Daily lag 365 shifts the weekday pattern, so retain it only inside the validated daily-to-weekly reaggregation workflow.
- `run_multifold_final_validation.py` now exposes `--missing-date-strategy`, writes `missing_sales_dates_audit.csv` when needed, and records the strategy, filled-day count, and an explicit unweighted-metrics warning in its manifest and run summary. Current retained validations had no filled dates.

Weekly-grain validation added 2026-06-24 and extended 2026-06-25:

- Grain: complete `W-WED` weeks aggregated from `daily_sales_data.csv`; 221 weekly rows from 2022-01-12 through 2026-04-01.
- Horizons: 4, 12, 26, and 52 weekly rows.
- Full baseline grid: `outputs_weekly_bakeoff_baselines_4_12_26_52` with 114/27/23/17 cutoffs at 4/12/26/52 weeks. Same-fold diagnostic ensembles beat seasonal naive at all four horizons, but they are candidate-selected on the same grid and remain exploratory.
- Nested validation before daily reaggregation: baseline/window pools, broad foundation pools, and standalone ML tree models did not beat `seasonal_naive_lag_52` robustly. The narrow seasonal-naive/TimesFM pool median beat mean WAPE at 4 and 12 weeks, but the 4-week mean edge depended on the 2025-12-03 holiday fold, seasonal naive had the better 4-week median WAPE, and the challenger did not survive broader-pool comparisons.
- Daily-to-weekly reaggregation resolved the main weekly phase issue. `daily_reagg_seasonal_naive_lag_364` is exactly equivalent to `seasonal_naive_lag_52` under `W-WED` buckets, but `daily_reagg_seasonal_naive_lag_365` aligns by calendar date and beat `seasonal_naive_lag_52` at all four horizons.
- A broad foundation pool that included `daily_reagg_seasonal_naive_lag_365` did not find an ensemble that beat standalone lag-365 at any weekly horizon. The 52-week `pool_median` beat native weekly `seasonal_naive_lag_52`, but still trailed lag-365.
- Weekly nested folds were stepped 4 weeks. Read them as overlapping windows, not independent folds, except at 4 weeks: effective independent windows are about 5.00 at 4w, 2.33 at 12w, 1.62 at 26w, and 1.08 at 52w.
- Weekly ML pool coverage: `sklearn_hist_gradient_boosting`, `sklearn_hist_gradient_boosting_direct`, `sklearn_random_forest`, `sklearn_extra_trees`, `sklearn_ridge_lags`, and `mlforecast_style_lightgbm` were run with `opening_info.csv`. None beat `seasonal_naive_lag_52`. Ridge emitted ill-conditioned-matrix warnings and performed poorly at longer horizons.
- The retired fixed `seasonal_naive_holiday_aligned_lag_52` candidate was tried for Thanksgiving/Christmas/New-Year alignment. It worsened the holiday folds because the holiday anchor can jump a full `W-WED` bucket when the holiday weekday changes; keep it out of active pools.

| Weekly horizon | Candidate | Mean WAPE | Mean bias | Folds | Wins vs `seasonal_naive_lag_52` | Verdict |
|---:|---|---:|---:|---:|---:|---|
| 4 | `daily_reagg_seasonal_naive_lag_365` | 0.0386 | 0.0039 | 5 | 3/5 | Primary weekly forecast |
| 4 | `seasonal_naive_lag_52` | 0.0489 | 0.0045 | 5 | benchmark | Benchmark |
| 4 | `pool_median` of `seasonal_naive_lag_52` + `timesfm_2_5` | 0.0455 | 0.0029 | 5 | 2/5 | Track as challenger only |
| 4 | lag-365 foundation `nested_inverse_wape_stack` | 0.0492 | 0.0030 | 5 | 3/5 | Worse than standalone lag-365 |
| 12 | `daily_reagg_seasonal_naive_lag_365` | 0.0410 | -0.0032 | 5 | 4/5 | Primary weekly forecast |
| 12 | `seasonal_naive_lag_52` | 0.0505 | -0.0031 | 5 | benchmark | Benchmark |
| 12 | `pool_median` of `seasonal_naive_lag_52` + `timesfm_2_5` | 0.0472 | 0.0000 | 5 | 3/5 | Track as challenger only |
| 12 | lag-365 foundation `pool_median` | 0.0523 | -0.0039 | 5 | 2/5 | Worse than standalone lag-365 |
| 26 | `daily_reagg_seasonal_naive_lag_365` | 0.0352 | -0.0108 | 5 | 4/5 | Primary weekly forecast; overlapping windows |
| 26 | `seasonal_naive_lag_52` | 0.0397 | -0.0117 | 5 | benchmark | Benchmark; overlapping windows |
| 26 | lag-365 foundation `pool_median` | 0.0401 | -0.0177 | 5 | 1/5 | Worse than standalone lag-365 |
| 52 | `daily_reagg_seasonal_naive_lag_365` | 0.0347 | 0.0000 | 2 | 2/2 | Primary weekly forecast; heavily overlapping |
| 52 | `seasonal_naive_lag_52` | 0.0389 | -0.0001 | 2 | benchmark | Benchmark; heavily overlapping |
| 52 | lag-365 foundation `pool_median` | 0.0378 | -0.0146 | 2 | 1/2 | Beats seasonal, worse than lag-365 |

Holiday/rest split from `outputs_weekly_multifold_*w_daily_reagg_pool`:

| Horizon | Segment | `daily_reagg_lag_365` WAPE | `seasonal_naive_lag_52` WAPE | Read |
|---:|---|---:|---:|---|
| 4 | Holiday weeks | 0.0418 | 0.0638 | Main improvement; 2025-12-03 fold drops from 0.1048 to 0.0496 |
| 4 | Rest weeks | 0.0364 | 0.0390 | Small improvement |
| 12 | Holiday weeks | 0.0409 | 0.0619 | Main improvement |
| 12 | Rest weeks | 0.0427 | 0.0452 | Small improvement |
| 26 | Holiday weeks | 0.0356 | 0.0454 | Improvement, but overlapping read |
| 52 | Holiday weeks | 0.0398 | 0.0578 | Improvement, but heavily overlapping read |

Fold-count caveat:

- The latest 28/91 phase-1 and foundation reruns used 3 rolling cutoffs per horizon. Phase 3 stacking trained on the earlier aligned cutoff and evaluated on 2 held-out cutoffs. Phase 5 is a single final holdout window.
- The phase-3/phase-5 stack metrics are contaminated at every horizon: the weight-fitting windows overlap the evaluation windows by 19 days at 28d (fit cutoff 2026-02-23), 31 days at 91d (fit cutoff 2025-11-01), ~5 months at 180d (fit cutoff 2025-08-01), and ~11 months at 365d (fit cutoff 2025-02-01). Standalone models like `sklearn_extra_trees` have no weight fitting and are unaffected.
- The 2026-06-10 multi-fold nested validations (`run_multifold_final_validation.py`, weights refit per fold leak-free) supersede those numbers: `seasonal_naive_lag_364` won 4 of 6 folds at 28 days, all 5 folds at 91 and 180 days, and the single feasible fold at 365 days. The 91/180-day folds overlap (28-day steps), so they are not fully independent; the 28-day folds do not overlap; the 365-day result rests on 1 nested fold plus a 17-window parameter-free sweep.
- Weekly nested validations use a 4-week grid step. At 12/26/52 weeks, consecutive holdouts overlap by 8/22/48 weeks respectively; report them as overlapping windows with the effective independent-window approximation above, not as independent folds.
- The latest 180/365 validation used 3 rolling cutoffs per horizon. This is intentionally underpowered.
- Tests with fewer folds can flip the apparent winner back to `seasonal_naive_lag_364`. Do not compare a naive-only, fewer-fold run against an ensemble run unless the ensemble is rebuilt and scored on the same folds.
- When fold count is reduced, report the result as a sensitivity check rather than a replacement recommendation unless phase 3/phase 5 are rerun under the same fold design.
- Weekly `data_gap_filled_flag` is summed into weekly rows but not consumed by model scoring or weighting. Multi-fold manifests and summaries now disclose the fill strategy and count and warn that affected rows are unweighted. Current weekly runs had `missing_days_filled = 0`; if a future run fills dates, inspect its audit and treat the metrics as sensitivity evidence unless those weeks are down-weighted.

Model additions in the latest rerun:

- StatsForecast `AutoARIMA`, `AutoETS`, `MSTL + AutoARIMA`, and `MSTL + AutoETS`.
- Chronos-Bolt small as a second foundation model beside TimesFM.
- Statsmodels `ExponentialSmoothing` and `SARIMAX` now run without fallback in the latest Statsmodels-fixed rerun. They did not improve the 28-day or 91-day production winners.
- Phase 4 was rerun with standalone `timesfm_2_5` included in interval calibration. Corrected 91-day standalone TimesFM coverage is 0.857 at the 80% level and 0.945 at the 95% level; the 91-day production stack coverage remains 0.857 at 80% and 0.956 at 95%.
- TimesFM is pinned to package `2.0.2`, which fixes short-horizon axis slicing and Hugging Face loading from the `2.0.0` package. The loader explicitly disables its newly effective `torch.compile` path so request startup latency remains predictable.
- Direct dependency pins for `timesfm==2.0.2`, `huggingface-hub==0.35.3`, and `httpx==0.27.2` keep TimesFM and Chronos loading reproducible in the project venv.

## Market-Level (Trade-Area) Forecasting

Added 2026-06-10 from the bu-level bakeoff (`run_market_bakeoff.py`, run_id `20260610T132950Z`, `outputs_market_bakeoff/`, 97 markets, 5 folds at 28 and 91 days). Targets the bu-level panel on its own terms (~88% of `daily_sales_data.csv` scope — see `DATA.md`; do not mix the two targets).

| Task | Use | Why |
|---|---|---|
| Individual trade-area forecasts | `market_timesfm` (TimesFM 2.5 per market, batched) | Median per-market WAPE 0.163-0.164 vs 0.180-0.193 for per-market seasonal naive; beats naive in 77-78% of markets at both horizons. |
| bu-total or like-for-like aggregate | Direct seasonal naive on the aggregate series | Bottom-up summing adds nothing (0.0608 vs 0.0609 at 28d); per-market model wins do not survive aggregation (TimesFM 0.077, pooled LightGBM 0.086 at the total level). |
| Young/new markets (< 1 year) | `pooled_lightgbm` or `market_timesfm` | Pooled model transfers sqm/format/days-since-open structure across markets; seasonal naive has no year-ago base. |

Notes:

- Per-market growth-adjusted naive collapses at 91 days (mean total WAPE 0.149, +8% bias): noisy per-market YoY ratios — often inflated by openings in the trailing year — extrapolate badly. Do not use it below the chain level.
- Like-for-like (markets with a physical unit open >= 365 days) behaves like the total: direct seasonal naive on the mature-market aggregate is the benchmark.
- Opening lift for scenario work comes from `estimate_market_opening_lift.py` (within-market ecomm-baseline counterfactual), not from these forecast models.

## Decision Rules

### 1. General sales forecasting

Use this when the goal is the most accurate expected sales forecast, not attribution.

Default choices:

| Forecast length | Use |
|---:|---|
| 1-28 days | `seasonal_naive_lag_364`; keep `final_28d_extra_trees_opening_timesfm_pool` as the opening-aware sensitivity comparison, and avoid Extra Trees unhedged on windows spanning major holidays |
| 29-91 days | `seasonal_naive_lag_364`; keep `final_91d_convex_stack_opening_timesfm_pool` as a sensitivity comparison only |
| 92-180 days | `seasonal_naive_lag_364` (won all 5 multi-fold folds); opening-sensitive models for scenario sensitivity when openings matter |
| 181-365 days | `seasonal_naive_lag_364` (won the leak-free fold and the 17-window sweep); opening-sensitive models when future openings materially affect the forecast |

Weekly-grain choices:

| Forecast length | Use |
|---:|---|
| 4 weeks | `daily_reagg_seasonal_naive_lag_365`; keep `seasonal_naive_lag_52` as benchmark |
| 12 weeks | `daily_reagg_seasonal_naive_lag_365`; keep `seasonal_naive_lag_52` as benchmark |
| 26 weeks | `daily_reagg_seasonal_naive_lag_365`; overlapping-window evidence, so report the caveat |
| 52 weeks | `daily_reagg_seasonal_naive_lag_365`; only about 1 independent annual read is feasible with current weekly history |

Implementation (primary, all horizons):

```powershell
python run_production_forecast.py `
  --sales-csv daily_sales_data.csv `
  --horizons 28,45,91,180,365 `
  --output-dir outputs_production_forecast
```

`--horizons` accepts unique daily horizons from 1 through 365. The seasonal-naive point path is computed once through the largest request and sliced. Primary output `outputs_production_forecast/production_forecast.csv` contains only:

```text
final_<h>d_seasonal_naive_production       (production forecast)
```

Rows include `run_id`, `forecast_origin`, `grain`, `horizon`, and `horizon_step`. Intermediate horizons use the first `h` steps of the smallest covering validation grid: 1-28 uses 28d, 29-91 uses 91d, 92-180 uses 180d, and 181-365 uses 365d unless an exact custom-horizon grid exists.

For a recurring custom horizon, run the full candidate pool and nested ensembles offline. `--reuse-cache` skips the run only when the manifest, artifacts, inputs, code fingerprints, modeling-package versions, and parameters still match:

```powershell
python run_multifold_final_validation.py `
  --sales-csv daily_sales_data.csv `
  --horizon 45 `
  --reuse-cache
```

After an exact grid exists, optionally package the pre-registered TimesFM blend beside the final rows in a separate diagnostic artifact:

```powershell
python run_production_forecast.py `
  --sales-csv daily_sales_data.csv `
  --horizons 45 `
  --include-challenger `
  --output-dir outputs_production_forecast_45d
```

This keeps `production_forecast.csv` final-only and writes `diagnostic_forecast.csv` with both final and challenger rows. A challenger is skipped when the requested horizon lacks an exact, non-degraded TimesFM validation grid.

Weekly implementation:

```powershell
python run_weekly_production_forecast.py `
  --sales-csv daily_sales_data.csv `
  --horizons 4,12,26,52 `
  --output-dir outputs_weekly_production_forecast
```

Primary weekly output: `outputs_weekly_production_forecast/weekly_production_forecast.csv` with rows:

```text
final_<h>w_daily_reagg_seasonal_naive_lag_365
benchmark_<h>w_seasonal_naive_lag_52
challenger_26w_pool_median_trend_seasonal       (26w only)
```

Intervals are residual quantiles from the daily-reaggregation weekly grid. Default interval mode is `global`; `--interval-mode segment` and `--interval-mode shrunken` are available for diagnostics but are not defaults because neither met the weekly coverage gates.

Intervals are residual quantiles from each rule's own recent multifold grid windows. The manifest records the requested horizon, source-grid horizon, grid path, row count, and window count. Full-pool custom-horizon validation defaults to `outputs_multifold_<h>d_validation/`.

The phase-6 package (`run_phase6.py`, see Implementation Commands below) remains available for the legacy stack/ML artifacts; after the 2026-06-10 multi-fold validations its winner-aligned rows are sensitivity comparisons, not production.

### 2. Like-for-like demand forecasting

Use this when the goal is to evaluate underlying demand trends without confusing expansion-driven growth with organic growth.

Recommended setup:

| Target | Opening features | Purpose |
|---|---|---|
| Existing-unit sales only | No | Cleanest benchmark for organic demand. |
| Total sales | Yes | Production forecast when unit openings affect future volume. |

Implementation notes:

- Build or maintain an existing-unit-only target if unit-level sales are available.
- Exclude sales from units opened inside the evaluation window when measuring mature-store demand.
- Keep total-sales forecasts as a separate track because the business still needs a system-wide forecast.

If only aggregate sales are available, the current pipeline cannot perfectly isolate like-for-like demand. In that case, use the opening-aware total-sales model and interpret the opening feature effects as directional, not causal proof.

### 3. Counterfactuals for incremental sales

Use this when the goal is to estimate incremental sales from a promotion, market event, pricing action, operational change, or new-unit opening.

The model should answer:

```text
What sales would we have expected if the event had not happened?
```

Recommended model choice:

| Counterfactual window | Recommended model family | Reason |
|---:|---|---|
| Up to 28 days | Extra Trees opening-aware model for the scenario delta, reported beside the `seasonal_naive_lag_364` benchmark | Extra Trees responds to opening features, which the counterfactual needs; seasonal naive is the more accurate pure forecast (4 of 6 folds, 2026-06-10), so report both. |
| 29-91 days | `seasonal_naive_lag_364` as the baseline forecast, paired with an opening/event-sensitive scenario model when the counterfactual needs to respond to the intervention | The convex stack lost all 5 folds of the multi-fold validation, and like seasonal naive it is not opening-sensitive in its fitted form. |
| 92-180 days | Opening-sensitive gradient boosting plus seasonal and stack benchmarks | Pure seasonal/stack models may forecast well, but cannot attribute opening effects alone. |
| 181-365 days | Opening-sensitive gradient boosting plus seasonal and stack benchmarks | Needed when the counterfactual must reason about openings over a full annual cycle. |

Do not use `seasonal_naive_lag_364` alone for opening-related incrementality. It is a strong benchmark, but it ignores opening features and therefore cannot distinguish organic demand from unit expansion.

Do not use the long-horizon stack alone for opening-related incrementality either. The latest 180/365 stack weights are mostly seasonal/TimesFM/StatsForecast inputs. Pair it with `final_180d_hist_gradient_boosting_opening_sensitive` or `final_365d_hist_gradient_boosting_opening_sensitive` when openings or ramp timing are part of the counterfactual.

Counterfactual workflow:

1. Define the intervention date and the counterfactual window.
2. Freeze all non-intervention inputs as observed or planned.
3. Create two feature sets:
   - Actual scenario: includes the event, opening, promotion, or operational change.
   - Counterfactual scenario: removes or neutralizes that event while keeping calendar, seasonality, and known external context unchanged.
4. Generate forecasts for both scenarios.
5. Calculate incremental sales:

```text
incremental_sales = actual_or_actual_scenario_forecast - counterfactual_forecast
```

6. Report total incrementality, daily incrementality, bias risk, and uncertainty intervals.

For historical events where actual sales are known:

```text
incremental_sales = observed_sales - counterfactual_forecast
```

For future/planned events:

```text
incremental_sales = planned_scenario_forecast - no_event_scenario_forecast
```

### 4. New-unit opening analysis

Use this when the project is specifically about how much sales growth comes from new units entering the system.

Required input:

```text
opening_info.csv
```

Current supported fields:

```text
Name
BU
Opening_date
```

Preferred future structure if unit-level sales become available:

```text
unit_id
open_date
market_area_no
unit_type
```

Opening features currently generated:

```text
new_unit_opened_flag
days_since_latest_opening
num_units_open
num_new_units_last_30_days
num_new_units_last_60_days
num_new_units_last_90_days
num_new_units_last_180_days
grand_opening_0_30_days
ramp_31_90_days
ramp_91_180_days
mature_180_plus_days
post_opening_ramp_flag
grand_opening_window_flag
```

Recommended benchmarks:

| Version | Sales included | Opening features | Purpose |
|---|---|---|---|
| A | Existing-unit only | No | Cleanest like-for-like model test. |
| B | Total sales | No | Diagnostic showing how much openings distort naive time-series models. |
| C | Total sales | Yes | Best production setup for total-sales forecasting. |

Version C should be the default production candidate for total sales. Version A should be the primary demand-model benchmark when unit-level data supports it.

Aggregate identifiability warning (2026-06-10): `estimate_opening_lift_event_study.py` estimated per-opening lift from total sales for all 10 known openings using a pre-opening-YoY-adjusted comparison. Estimates ranged from -15.6% to +6.4% of chain sales with no consistent sign or ramp shape — an order of magnitude larger than any plausible single-unit contribution — because chain-level macro swings dominate. Per-unit opening effects are NOT identifiable from aggregate data. Consequences: (a) do not apply event-study uplifts to production forecasts; (b) treat ML opening-feature effects as directional at best; (c) unit-level daily sales remain the single highest-leverage data improvement for opening analytics.

### 5. Promotion or campaign incrementality

For promotions, the opening features should remain in both the actual and counterfactual scenarios unless the promotion is tied directly to a new-unit opening.

Recommended setup:

| Input | Actual scenario | Counterfactual scenario |
|---|---|---|
| Calendar features | Same as observed | Same as observed |
| Opening features | Same as observed | Same as observed |
| Promotion flag or spend | Observed/planned value | Zero or baseline value |
| Sales target | Observed sales if historical | Forecasted scenario sales if future |

Model choice:

- Use `seasonal_naive_lag_364` as the baseline for short campaign windows, with the 28-day Extra Trees model as the feature-responsive scenario comparison (avoid Extra Trees unhedged across major holidays).
- Use `seasonal_naive_lag_364` as the baseline when the impact window extends past one month; the 91-day convex stack is a sensitivity comparison only after the multi-fold validation.
- For longer windows, use an opening-sensitive model and compare against the seasonal benchmark.

### 6. Model monitoring and refresh

Refresh the validation when any of these occur:

- A new unit opens.
- A new sales file extends the history by at least 4 weeks.
- A major holiday, promotion, pricing, or operational pattern changes.
- The forecast horizon changes materially.
- Counterfactual work requires windows beyond the currently validated 28, 91, 180, or 365 days.

Recommended cadence:

| Task | Cadence |
|---|---|
| Update production forecast | Weekly or after each data refresh. |
| Re-run 28/91 validation | Monthly or after major business changes. |
| Re-run 180/365 validation | Quarterly or when long-range planning is needed. |
| Re-check counterfactual calibration | Before each major incrementality readout. |

Monitor realized production packages after each data refresh:

```powershell
python run_forecast_monitor.py `
  --forecast-csv outputs_production_forecast/production_forecast.csv `
  --sales-csv daily_sales_data.csv `
  --log-csv outputs_forecast_monitor/monitoring_log.csv
```

The monitor uses explicit row horizon/grain metadata and manifest-provided interval grids when available. When the supplied production file has a packaged sibling `diagnostic_forecast.csv`, the monitor reads that file automatically so challenger rows are adjudicated. Legacy forecast files still fall back to model-name parsing and the original 28/91/180/365 or 4/12/26/52 buckets.

## Implementation Commands

### Full opening-aware bakeoff

```powershell
python run_bakeoff.py `
  --sales-csv daily_sales_data.csv `
  --opening-info opening_info.csv `
  --horizons 28,91 `
  --output-dir outputs_opening_phase1
```

### Long-horizon opening-aware validation

```powershell
python run_bakeoff.py `
  --sales-csv daily_sales_data.csv `
  --opening-info opening_info.csv `
  --horizons 180,365 `
  --max-cutoffs 3 `
  --output-dir outputs_opening_long_horizons
```

### TimesFM backtests

```powershell
python run_timesfm_backtests.py `
  --sales-csv daily_sales_data.csv `
  --output-dir outputs_opening_timesfm_backtests
```

### Prophet and TimesFM benchmark

```powershell
python run_prophet_timesfm_benchmark.py `
  --sales-csv daily_sales_data.csv `
  --output-dir outputs_prophet_timesfm
```

### Final production package

```powershell
python run_phase6.py `
  --sales-csv daily_sales_data.csv `
  --opening-info opening_info.csv `
  --phase3-metadata outputs_opening_phase3_statsmodels_timesfm25_venv/phase3_metadata.json `
  --phase4-predictions outputs_opening_phase4_statsmodels_timesfm25_recalibrated_venv/phase4_calibrated_predictions.csv `
  --horizons 28,91 `
  --output-dir outputs_opening_phase6_statsmodels_timesfm25_recalibrated_venv
```

### Long-horizon production package

```powershell
python run_phase6.py `
  --sales-csv daily_sales_data.csv `
  --opening-info opening_info.csv `
  --phase3-metadata outputs_opening_phase3_long_stats_chronos_venv/phase3_metadata.json `
  --phase4-predictions outputs_opening_phase4_long_stats_chronos_venv/phase4_calibrated_predictions.csv `
  --horizons 180,365 `
  --output-dir outputs_opening_phase6_long_stats_chronos_venv
```

This writes both the pure accuracy seasonal benchmarks and the opening-sensitive long-horizon candidates:

```text
final_180d_seasonal_naive_benchmark
final_180d_hist_gradient_boosting_opening_sensitive
final_365d_seasonal_naive_benchmark
final_365d_lightgbm_opening_sensitive
```

Long-horizon bakeoffs now also include `sklearn_hist_gradient_boosting_direct`, a direct multi-step comparator that trains separate horizon-step models instead of recursively feeding predictions back into lag features.

### Opening counterfactual scenario file

To create a no-future-opening scenario:

```powershell
python create_opening_scenario.py `
  --opening-info opening_info.csv `
  --output-csv outputs_counterfactual/opening_info_no_future_after_2026_01_01.csv `
  --mode remove_on_or_after `
  --start-date 2026-01-01
```

Then run phase 6 once with the actual opening file and once with the adjusted opening file. Compare the two forecast outputs with:

```powershell
python run_counterfactual.py `
  --actual-forecast outputs_actual/phase6_final_forecast.csv `
  --counterfactual-forecast outputs_no_event/phase6_final_forecast.csv `
  --actual-model final_365d_lightgbm_opening_sensitive `
  --counterfactual-model final_365d_lightgbm_opening_sensitive `
  --output-dir outputs_counterfactual
```

For historical calibration, run paired backtests with the real opening file and a no-event opening file, then compare them with:

```powershell
python calibrate_counterfactual_from_backtests.py `
  --actual-backtest outputs_actual/model_backtest_predictions.csv `
  --counterfactual-backtest outputs_no_event/model_backtest_predictions.csv `
  --model-name sklearn_hist_gradient_boosting `
  --start-date 2025-07-16 `
  --end-date 2025-10-14 `
  --output-dir outputs_counterfactual_calibration
```

### Unit-level like-for-like targets

When unit-level sales are available, prepare total, existing-unit, and new-unit targets with:

```powershell
python prepare_unit_level_targets.py `
  --unit-sales-csv unit_daily_sales.csv `
  --opening-info opening_info.csv `
  --output-csv outputs_unit_level/unit_level_targets.csv
```

Expected unit-level sales fields:

```text
unit_id
date or transaction_date
sales or net_sales
```

### New-unit ramp curve

When unit-level sales are available, estimate the opening ramp curve with:

```powershell
python fit_opening_ramp_curve.py `
  --unit-sales-csv unit_daily_sales.csv `
  --opening-info opening_info.csv `
  --output-dir outputs_ramp_curve
```

This creates:

```text
daily_opening_ramp_curve.csv
opening_ramp_band_summary.csv
```

## Reporting Templates

### Forecast report

Include:

- Forecast horizon.
- Selected model.
- Forecast date range.
- Forecast total.
- WAPE and bias from the relevant validation.
- Number of validation folds and whether the metric came from rolling cutoffs, phase-3 held-out cutoffs, or one final holdout.
- Interval coverage from final holdout, when available.
- Known caveats, especially whether the model uses opening features.

### Counterfactual report

Include:

- Intervention definition.
- Counterfactual assumption.
- Model used.
- Counterfactual date range.
- Observed or planned scenario sales.
- Counterfactual sales.
- Incremental sales.
- Incremental percentage lift.
- Uncertainty interval.
- Sensitivity check against the seasonal benchmark.

Suggested table:

| Metric | Value |
|---|---:|
| Observed or planned scenario sales | |
| Counterfactual sales | |
| Incremental sales | |
| Incremental lift | |
| Lower interval | |
| Upper interval | |

## Near-Term Improvements

1. Done: extend phase 5 and phase 6 to support configurable horizons and package 180-day and 365-day outputs.
2. Done: add an opening scenario generator and counterfactual comparison utility.
3. Done: add a unit-level target preparation script for existing-unit and new-unit sales, pending unit-level input data.
4. Done: add a new-unit ramp-curve estimator, pending unit-level input data.
5. Done: add model cards for each production candidate, including intended use, validation horizon, and counterfactual suitability.
6. Done (2026-06-10): multi-fold nested final validation at 91 days (`run_multifold_final_validation.py`); seasonal naive won all 5 folds and is now the 91-day production recommendation.
7. Implemented and tracking (refreshed 2026-09-17): `explore_naive_beaters.py` writes a durable exploration-versus-holdout scorecard for the pre-registered fixed 0.75 seasonal-naive / 0.25 TimesFM blend. The source snapshot is unchanged through 2026-08-29, so the confirmation metrics remain 28d 0.0582 -> 0.0565 across 5 non-overlapping windows (3/5 wins, worst loss +0.0033) and 91d 0.0627 -> 0.0610 across 3 overlapping windows (3/3 wins, about 1.62 effective windows). No post-registration 180/365-day windows are available. Keep it as a packaged diagnostic challenger. Artifacts: `outputs_naive_timesfm_challenger_sep2026`, `outputs_production_forecast_aug2026`, and `outputs_forecast_monitor_aug2026`.
8. Done (2026-06-10): multi-fold nested validation at 28 days (6 non-overlapping folds, run_id `20260610T044622Z`); seasonal naive won 4 of 6 folds and is now the 28-day production recommendation, with Extra Trees retained as the opening-aware scenario model.
9. Done (2026-06-10): multi-fold nested validation at 180 days (5 folds, run_id `20260610T112337Z`) and 365 days (1 feasible fold, run_id `20260610T113121Z`); seasonal naive won everywhere and the long-horizon stacks were demoted to sensitivity comparators. Their earlier focused-run wins traced to weight-fitting windows overlapping the eval windows by ~5 and ~11 months.
10. Done (2026-06-10): `opening_info.csv` grew from 4 to 10 openings (2 with fully observed ramps, 3 planned after the current data end). The 28/91-day multifold runs were rerun with the new file (run_ids `20260610T124426Z`/`20260610T124857Z`): no verdict changed, and richer opening features slightly worsened the opening-aware ML models. The aggregate event study found per-unit lift unidentifiable (see the warning in section 4). The production forecast manifest now lists planned openings inside each forecast window as an explicit unquantified caveat.
11. Done (2026-07-09): multi-fold validation now audits and discloses missing-date filling. A fixed daily lag-364/lag-365 calendar blend was also tested and rejected at every horizon; no production model changed.
12. Done (2026-09-17): refreshed the exact registered weekly 26w trend/seasonal pool on `latest_sls_aug.csv`. The `pool_median` failed confirmation (WAPE 0.03658 vs 0.03511 for lag-365; 2/6 wins on heavily overlapping windows), so the weekly production default is unchanged.
