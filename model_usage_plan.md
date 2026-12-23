# Forecasting and Counterfactual Model Usage Plan

Last updated 2026-12-22. Production point models remain unchanged. Cumulative totals now default to a centered 80% band.

This document describes which validated models and ensembles to use for different project types, and how to implement each workflow with the current bakeoff pipeline.

Dated studies, superseded results and run folders are in the [research log](research_log.md).

## Current status

| Use case | Production model | Interval guidance | Challengers being tracked |
|---|---|---|---|
| Daily total sales, 1-365 days | `seasonal_naive_lag_364` | `global` bands from up to 8 completed windows. Treat as diagnostic: December coverage was 60.0-73.5% at the 80% level and 92.6-95.8% at the 95% level. | Frozen from December 14: calendar-aware lag 364 with `calendar_adaptive` bands, and the [holiday set](#holiday-set). Its primary candidate is the holiday path with 25% recent sales and 25% TimesFM. The older 75/25 naive/TimesFM blend is packaged separately. |
| Weekly total sales, 4, 12, 26 and 52 weeks | `daily_reagg_seasonal_naive_lag_365` | `global` bands from up to 8 completed windows. Treat as diagnostic: December coverage was 46.5-66.9% at the 80% level and 81.8-88.2% at the 95% level. | Bands: `recent8` and `adaptive`. The packaged 26-week `pool_median` failed confirmation and is a diagnostic row only. |
| Cumulative daily totals | `seasonal_naive_lag_364`, summed without a bias correction | Centered 80% band at 180 and 365 days. Diagnostic only. Do not sum daily endpoints. | Frozen from December 14: the magnitude rule at 28 days and the averaged correction at 28, 91 and 180 days. |
| Individual trade areas, 28 and 91 days | `market_timesfm` | None recorded | None recorded |
| bu-total or like-for-like aggregate | Seasonal naive on the aggregate series | None recorded | None recorded |
| Opening scenarios, not a pure accuracy forecast | 28 days: `final_28d_extra_trees_opening_timesfm_pool`. 180 days: `final_180d_hist_gradient_boosting_opening_sensitive`. 365 days: `final_365d_hist_gradient_boosting_opening_sensitive`. | None recorded | None recorded |

### Frozen challengers

`freeze_challengers.py` saves each challenger's forecasts before their actuals
arrive. The first set uses sales through December 14, 2026. Its rules, file hash
and review rule are in
[challengers_20261214.json](registrations/challengers_20261214.json).

| Challenger | Horizons | Judged on | Change to the December 14 total |
|---|---|---|---:|
| `calendar` | 28, 91, 180, 365 days | Daily WAPE | 0.0% |
| `calendar_magnitude` | 28 days | Total error | −2.9% |
| `calendar_grid_average` | 28, 91, 180 days | Total error | −1.6%, −1.4%, −1.1% |

- The first 28-day window closes on January 11, 2027.
- Freeze a new set after each refresh, at 28-day steps. Review after six
  non-overlapping 28-day windows.
- Promote a challenger only if its pooled loss is lower, at least four of six
  windows improve, and dropping its best window does not reverse the result.
- The nested selector, half-gap, persistence and decay corrections are no longer
  tracked. The [robustness review](research_log.md#robustness-review-and-frozen-challengers)
  gives the reasons.

### Six-window review

Each registered monitor run rebuilds `six_window_review.json` beside its log
from the current sales snapshot and the frozen CSVs. To check progress
independently, including before any actuals arrive, run from the repo root
with a sales file covering the full review period.

```powershell
python run_challenger_review.py --set calendar --sales-csv outputs_refresh_YYYYMMDD/daily_sales.csv
python run_challenger_review.py --set holidays --sales-csv outputs_refresh_YYYYMMDD/daily_sales.csv
```

Keep registrations in `registrations/` and each frozen CSV under
`outputs_<run_id>/challenger_forecasts.csv`. The standalone reports go to
`outputs_challengers_monitor/` and `outputs_challengers_holidays_monitor/`.
The first six scheduled windows start December 15, 2026 and finish May 31,
2027. Missing registrations, files or observed dates keep the result pending.
No later window substitutes for a missing one. A hash or rule mismatch
invalidates the run. Use the report from the last successful refresh only.

Daily loss sums absolute daily errors. Total loss uses the absolute error
of each 28-day sum. Pool the losses over actual sales volume. Compare
losses to cents and count strict wins. Remove the largest absolute loss
reduction and require at least a tie on the remaining five windows.
The holiday primary must pass against both production and calendar.
Only the top-level `eligible` list qualifies for review. Production does
not switch automatically.

### Holiday set

A second set targets daily WAPE. It was frozen on December 22, 2026 from the same
sales, before their results were known. See
[challengers_holidays_20261214.json](registrations/challengers_holidays_20261214.json).
Daily WAPE below leaves out windows that touch 2024 and uses the same origins in
every row.

| Path | 28 days | 91 days | 180 days |
|---|---:|---:|---:|
| Production, lag 364 | 6.95% | 6.56% | 6.45% |
| `calendar` | 6.51% | 6.08% | 5.98% |
| `holidays`: more holiday dates | 6.26% | 5.83% | 5.60% |
| `holidays_recent25`: plus 25% recent weekday averages | 5.80% | 5.59% | 5.49% |
| `holidays_timesfm25`: holidays plus 25% TimesFM 2.5 | 5.72% | 5.42% | 5.34% |
| `holidays_recent25_timesfm25`: both | 5.54% | 5.43% | 5.43% |
| `holidays_neuralprophet25`: holidays plus 25% NeuralProphet | 5.97% | 5.66% | not run |

- **Primary candidate:** `challenger_28d_holidays_recent25_timesfm25`. The other rows
  show which part helps. Do not promote one for being the best of several.
- **Holiday dates** keep the holiday path in every blend.
- **365 days:** only `holidays` is frozen. It scores 5.55% against 6.54% for
  production, on about one separate period.
- **January 2, 2027** may be too high. It is 28% above the largest day of the past
  year.
- The rules were chosen after seeing these errors, so only the frozen forecasts can
  confirm them. They use the promotion rule above.

The [study notes](research_log.md#holiday-recent-sales-and-model-blends) give the
intervals and limits.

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

The metrics and fold history behind the daily rows are in the [June 10 validation](research_log.md#june-10-multi-fold-validation-and-fold-count-caveat). The weekly evidence is in the [weekly-grain validation](research_log.md#weekly-grain-validation). Output folders are in the [run inventory](research_log.md#run-inventory-and-artifact-notes).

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

#### Intervals for cumulative totals

Treat bands as diagnostic. Avoid summing daily endpoints. Coverage is in the [December refresh](research_log.md#december-refresh-and-interval-correction).

`run_production_forecast.py` writes one 80% band each for the 180- and 365-day
totals. The default `centered` mode takes the 80th percentile of the absolute
relative errors of the last eight complete windows and applies it on both sides
of the forecast. There is no 95% band because eight overlapping windows cannot
support one.

| Total, 80% band | `centered` | `relative` (old default) |
|---|---:|---:|
| 180 days | 21 of 23 | 4 of 23 |
| 365 days | 9 of 9 | 0 of 9 |

These origins cover about four separate 180-day periods and one 365-day period.
The band also follows recent errors. On December 14 it was only ±1.6% at 180 days
and ±1.3% at 365 days because the last eight windows were calm. Calibrating on all
windows clear of 2020–21 gives about ±12% at both horizons. Use that wider range
when a sudden shift like 2024 would matter to the decision.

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

### 7. Fold counts and overlapping windows

Use these rules when reading or reporting a validation result.

- Weekly nested validations use a 4-week grid step. At 12/26/52 weeks, consecutive holdouts overlap by 8/22/48 weeks respectively; report them as overlapping windows with the effective independent-window approximation in the [weekly-grain validation](research_log.md#weekly-grain-validation), not as independent folds.
- Tests with fewer folds can flip the apparent winner back to `seasonal_naive_lag_364`. Do not compare a naive-only, fewer-fold run against an ensemble run unless the ensemble is rebuilt and scored on the same folds.
- When fold count is reduced, report the result as a sensitivity check rather than a replacement recommendation unless phase 3/phase 5 are rerun under the same fold design.
- Weekly `data_gap_filled_flag` is summed into weekly rows but not consumed by model scoring or weighting. Multi-fold manifests and summaries now disclose the fill strategy and count and warn that affected rows are unweighted. Current weekly runs had `missing_days_filled = 0`; if a future run fills dates, inspect its audit and treat the metrics as sensitivity evidence unless those weeks are down-weighted.

### 8. Evidence needed for a correction or band

Run `python study_significance.py` after the study scripts. It scores every
challenger with and without windows that touch 2024, and gives a block-bootstrap
interval and the number of non-overlapping periods.

- Quote both samples. Most of the bias-correction gain comes from 2024.
- Treat fewer than ten non-overlapping periods as a rough guide only. No 365-day
  comparison has enough periods to support a decision.
- The intervals do not protect a rule that was chosen after seeing the results.
  Those rules need frozen forecasts.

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

## Implementation Commands

Freeze the challengers for a new cutoff, then score them once sales arrive. The
refresh folder needs `daily_sales.csv`, the daily validation grids and a production
package built from the same sales file:

```powershell
python freeze_challengers.py --refresh-dir outputs_refresh_YYYYMMDD
python run_forecast_monitor.py `
  --forecast-csv outputs_challengers_20261214/challenger_forecasts.csv `
  --registration registrations/challengers_20261214.json `
  --sales-csv <refreshed daily_sales.csv> `
  --log-csv outputs_challengers_monitor/monitoring_log.csv
```

The monitor stops if the forecast file has changed since registration. It
excludes interpolated days and weeks containing them from step scores and
bias alarms. It scores a total only when every day in its window has an actual.

The holiday set also needs TimesFM and NeuralProphet forecasts from the same cutoff.
Keep the component manifests alongside the CSVs. When present, the holiday
backtest and freeze check the CSV and sales snapshot against those manifests.
NeuralProphet runs in WSL. All cutoffs together take a few minutes:

```powershell
python run_blend_components.py fit timesfm_2_5 --refresh-dir outputs_refresh_YYYYMMDD --output-dir outputs_blend_components_YYYYMMDD
wsl bash -lc '~/.venvs/neuralprophet-screen/bin/python run_blend_components.py fit neuralprophet_trend --workers 5 --refresh-dir outputs_refresh_YYYYMMDD --output-dir outputs_blend_components_YYYYMMDD'
python run_blend_components.py assemble timesfm_2_5 --refresh-dir outputs_refresh_YYYYMMDD --output-dir outputs_blend_components_YYYYMMDD
python run_blend_components.py assemble neuralprophet_trend --refresh-dir outputs_refresh_YYYYMMDD --output-dir outputs_blend_components_YYYYMMDD
python freeze_challengers.py --set holidays --refresh-dir outputs_refresh_YYYYMMDD --components-dir outputs_blend_components_YYYYMMDD
```

Score it with the same monitor command, using
`outputs_challengers_holidays_20261214/challenger_forecasts.csv`,
`registrations/challengers_holidays_20261214.json` and its own log folder,
`outputs_challengers_holidays_monitor/`.
Holiday step comparisons with production use `adjudication`. Comparisons
with the calendar challenger use `calendar_adjudication` and the columns
`wape_diff_vs_calendar` and `bias_diff_vs_calendar`. Negative WAPE differences
favor the holiday challenger. Check for 28 observed days before counting
a window toward the six-window review.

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

Next steps for the December challengers:

1. After January 11, 2027, refresh sales and score both frozen sets with the
   monitor commands in [Implementation Commands](#implementation-commands).
2. Freeze the next two sets from the same refresh.
3. Compare the largest daily misses with a promotion and closure calendar. The
   covariate model already accepts one, see `covariate_data_spec.md`.

The active implementation handoff is [Active handoff — 2026-09-08](plan.md#active-handoff--2026-09-08).
Items 1-3 completed cumulative-interval leakage repair, refreshed challenger
evidence and the bounded TiRex-2/TabPFN-TS screen. Follow-on market/covariate
and structural ensembles remain planned. These experiments do not change the
validated production defaults above.

Item 7 is still open. Completed items 1-6 and 8-12 are in the [research log](research_log.md#completed-near-term-items).

7. Implemented and tracking (refreshed 2026-09-17): `explore_naive_beaters.py` writes a durable exploration-versus-holdout scorecard for the pre-registered fixed 0.75 seasonal-naive / 0.25 TimesFM blend. The source snapshot is unchanged through 2026-08-29, so the confirmation metrics remain 28d 0.0582 -> 0.0565 across 5 non-overlapping windows (3/5 wins, worst loss +0.0033) and 91d 0.0627 -> 0.0610 across 3 overlapping windows (3/3 wins, about 1.62 effective windows). No post-registration 180/365-day windows are available. Keep it as a packaged diagnostic challenger. Artifacts: `outputs_naive_timesfm_challenger_sep2026`, `outputs_production_forecast_aug2026`, and `outputs_forecast_monitor_aug2026`.
