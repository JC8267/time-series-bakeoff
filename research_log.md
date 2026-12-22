# Research Log

This file records what was tried in this project, newest first. Each entry reflects its own date and data. Words such as "latest", "current" and "production" are as first written and refer to that date. Current decisions are in the [usage plan](model_usage_plan.md).

Dates come from the text or from the commit that added it.

| Date | Entry |
|---|---|
| 2026-12-22 | [Holiday, recent-sales and model blends](#holiday-recent-sales-and-model-blends) |
| 2026-12-22 | [Robustness review and frozen challengers](#robustness-review-and-frozen-challengers) |
| 2026-12-18 | [Nested rolling bias selection](#nested-rolling-bias-selection) |
| 2026-12-17 | [Conditional bias corrections](#conditional-bias-corrections) |
| 2026-12-17 | [Predicting sustained forecast bias](#predicting-sustained-forecast-bias) |
| 2026-12-17 | [Cumulative sales simulation](#cumulative-sales-simulation) |
| 2026-12-17 | [Calendar-aware daily adaptive intervals](#calendar-aware-daily-adaptive-intervals) |
| 2026-12-17 | [Calendar-aware seasonal naive backtest](#calendar-aware-seasonal-naive-backtest) |
| 2026-12-17 | [Adaptive interval calibration](#adaptive-interval-calibration) |
| 2026-12-17 | [December interval history study](#december-interval-history-study) |
| 2026-12-17 | [December refresh and interval correction](#december-refresh-and-interval-correction) |
| 2026-09-25 | [NeuralProphet screen and 365-day extension](#neuralprophet-screen-and-365-day-extension) |
| 2026-09-25 | [Run inventory and artifact notes](#run-inventory-and-artifact-notes) |
| 2026-09-21 | [New-model screen: TiRex-2, TabPFN-TS and TabFM](#new-model-screen-tirex-2-tabpfn-ts-and-tabfm) |
| 2026-09-17 | [Challenger evidence scorecard](#challenger-evidence-scorecard) |
| 2026-09-17 | [Completed near-term items](#completed-near-term-items) |
| 2026-07-09 | [July 9 validation and data-quality updates](#july-9-validation-and-data-quality-updates) |
| 2026-07-02 | [July 2 validation updates](#july-2-validation-updates) |
| 2026-06-25 | [Seasonal trend and averaging experiment](#seasonal-trend-and-averaging-experiment) |
| 2026-06-25 | [Overlap-aware significance tests](#overlap-aware-significance-tests) |
| 2026-06-25 | [Interval coverage backtest](#interval-coverage-backtest) |
| 2026-06-24 to 2026-06-25 | [Weekly-grain validation](#weekly-grain-validation) |
| 2026-06-10 | [June 10 multi-fold validation and fold-count caveat](#june-10-multi-fold-validation-and-fold-count-caveat) |
| 2026-06-10 | [Model additions](#model-additions) |

## Holiday, recent-sales and model blends

Date: 2026-12-22. Sales end on December 14, 2026.

At 28 days the calendar forecast had 6.37% daily WAPE on origins from 2025 and 2026.
Knowing the exact 28-day total would only lower it to 5.49%, so most of the error is
timing within the window. The worst 10% of days held 39% of it, and many were
holidays the calendar rule does not move.

`run_holiday_backtest.py` adds three things to the calendar path:

- **Holidays:** Veterans Day, Juneteenth, December 22 to January 2, July 3 and July 5
  effects move to this year's date. The Mondays of Martin Luther King Jr. Day,
  Presidents' Day and Columbus Day are aligned.
- **Recent sales:** a 25% weight on weekday averages of the last 56 days without
  holidays, moved by last year's seasonal change.
- **Models:** a 25% weight on TimesFM 2.5 or NeuralProphet trend, from
  `run_blend_components.py`.

The table shows the change in daily WAPE in percentage points, without windows that
touch 2024, with a 95% block-bootstrap interval. Negative is better.

| Comparison | 28 days | 91 days | 180 days |
|---|---:|---:|---:|
| `holidays` against calendar | −0.22 (−0.49 to +0.03) | −0.26 (−0.48 to −0.06) | −0.36 (−0.53 to −0.20) |
| `holidays_recent25` against calendar | −0.80 (−1.12 to −0.49) | −0.56 (−0.85 to −0.26) | −0.55 (−0.72 to −0.36) |
| `holidays_recent25_timesfm25` against calendar | −0.98 (−1.49 to −0.51) | −0.65 (−1.03 to −0.31) | −0.55 (−0.74 to −0.33) |
| `holidays_recent25_timesfm25` against production | −1.42 (−2.13 to −0.76) | −1.13 (−1.75 to −0.52) | −1.03 (−1.46 to −0.54) |
| `holidays_recent25_timesfm25` against the 75/25 naive/TimesFM blend | −0.90 (−1.50 to −0.39) | −0.72 (−1.21 to −0.23) | −0.75 (−1.09 to −0.41) |

Rows with a model use origins from May 2023: 33, 29 and 22 origins, or 33, 8 and 4
separate periods. The first two rows also use 2019: 43, 37 and 27 origins.

What we learned:

- **Holiday dates should not be blended.** Mixing ordinary weekdays into them raises
  28-day WAPE from 5.91% to 6.11%.
- **More holiday dates did not help before 2024 at 28 days** (7.27% against 7.14%).
  Their gain comes from 2025 and 2026.
- **TimesFM** adds 0.26 points at 28 days on top of recent sales (0.04 to 0.51). At
  91 and 180 days the extra gain is not distinguishable from zero. Its regenerated
  forecasts match every saved one to within one part in a million.
- **NeuralProphet** is weaker than TimesFM in every blend and depends on its random
  start. The saved runs did not fix the PyTorch seed. The new script does, but each
  path is still one draw. See the seed check below.
- **January 2** keeps last year's January 3 effect as well as its own. Moving that
  effect too was slightly worse at every horizon, so the rule was left alone.
- **Rejected in a quick screen:** averaging two or three prior years' daily patterns,
  separate Store and Online forecasts, and a 40% or larger recent-sales weight.

### NeuralProphet seed check

Each of the 48 cutoffs at 28 days was refitted with five seeds. The gap is between the
highest and lowest 28-day total.

| Cutoff year | Median gap between seeds |
|---|---:|
| 2023 | 16.9% |
| 2024 | 14.1% |
| 2025 | 3.0% |
| 2026 | 1.9% |

- Over all cutoffs the median gap was 5.2%, the 90th percentile 16.8% and the largest
  30%. Backtest scores from 2023 and 2024 therefore partly reflect the seed.
- October 19, 2026 is an extreme case. Refitting it moved the forecast by about 20% and
  that window's 75/25 blend from 7.33% to 10.07% WAPE. Across 30 seeds its total ranged
  from 1.8% below to 22.8% above the saved run.
- The frozen 28-day path from December 14 looks representative. Its five seeds differ by
  1.9%, and the frozen one is 0.4% above the average of the other four.
- The September lead over the TimesFM blend was 0.07 points of WAPE. A different seed
  could plausibly erase it.
- These refits were a one-off check and are not saved in an output folder. Averaging
  about five seeds would steady the forecast, but it would be a new recipe.

### Limits

The dates, the 56-day window, the 25% weight and the holiday protection were chosen
after seeing these errors. The intervals do not correct for that. All rules are
frozen in `registrations/challengers_holidays_20261214.json`.

## Robustness review and frozen challengers

Date: 2026-12-22. Sales still end on December 14, 2026.

`study_significance.py` rescored the December studies with and without windows
that touch 2024. Results are in `outputs_study_significance/`. The table shows
the change in total error against the calendar forecast, in percentage points,
with a 95% block-bootstrap interval. Negative is better. All rows use the matched
grid.

| Correction | Sample | 28 days | 91 days | 180 days |
|---|---|---:|---:|---:|
| Origins (separate periods) | all | 40 (40) | 35 (9) | 29 (5) |
| | without 2024 | 26 (26) | 23 (6) | 20 (3) |
| Magnitude | all | −2.90 (−4.15 to −1.74) | −3.06 (−5.69 to −0.68) | −2.54 (−5.89 to +0.07) |
| | without 2024 | −0.41 (−1.01 to +0.09) | −0.35 (−1.04 to 0.00) | +0.02 (−0.28 to +0.35) |
| Nested selector | all | −4.06 (−6.40 to −2.02) | −2.78 (−6.06 to −0.05) | +0.09 (−1.01 to +1.23) |
| | without 2024 | −0.04 (−0.81 to +0.75) | +0.12 (−0.42 to +0.64) | +0.81 (−0.02 to +1.99) |
| Average of 96 settings | all | −3.05 (−4.44 to −1.80) | −2.83 (−5.24 to −0.68) | −2.18 (−4.76 to −0.10) |
| | without 2024 | −0.41 (−0.92 to +0.02) | −0.40 (−0.98 to −0.03) | −0.20 (−0.52 to +0.05) |

The 28-day intervals treat each origin as separate, although the 2024 shift lasted
about a year, so they are too narrow. At 365 days there are only one or two
separate periods and no interval is given.

What changed as a result:

- **Nested selector:** no longer tracked. It has no gain outside 2024. At 180 days
  it switched to a full-strength correction in September 2024 and carried cuts of
  about 7% into early 2025.
- **Averaged correction:** added as `grid_average` in `run_nested_bias.py` and
  frozen as a challenger. It was chosen after its backtest was seen.
- **Annual totals:** the 0.97% calendar WAPE below covers only origins from
  November 2024 onward, because the study waits for eight training windows. The
  longer sample in `extended_clean.csv` starts in May 2023 and gives 7.21% for
  calendar and 5.62% for magnitude. That is about three separate periods, so
  neither result settles whether to correct annual totals.
- **Daily calendar rules:** the clearest gain that holds up. On the clean grid daily
  WAPE falls by 0.59 points at 28 days (0.22 to 1.06) and 0.58 at 91 days (0.27 to
  0.89) without 2024. Weekly gains are not reliable, so weekly stays on lag 365.
- **Simulated totals:** the two-component and seven-day block bands have no
  consistent advantage across grids. Neither is tracked.
- **Production totals:** the default band is now `centered`, the same rule as
  `recent8`. See the [usage plan](model_usage_plan.md#intervals-for-cumulative-totals).

`run_bias_backtest.py` now writes the longer sample that `extended_check.py`
produced. Every study reads sales through `study_data.py`, accepts `--end`, and
saves a manifest.

## Nested rolling bias selection

Date: 2026-12-18.

Run `python run_nested_bias.py` after the bias runner. The 96 combinations
use absolute 84-day gap thresholds of 2.5%, 5%, 7.5% and 10%, strengths
of 25%, 50%, 75% and 100%, and half-lives of 28, 56, 84, 180 or 365 days
or no decay. For each horizon and origin, minimize pooled cumulative WAPE
on at least eight completed earlier windows. Equal scores favor higher
thresholds, then lower strength and faster decay. Calendar is an external
benchmark. Forecast dates are spaced 28 days apart and long windows overlap.

| Days | Outer origins | Calendar WAPE | Nested WAPE | Nested bias | Dec 14 threshold / strength / half-life |
|---|---:|---:|---:|---:|---|
| 28 | 40 | 7.48% | 3.42% | +0.41% | 7.5% / 100% / 365 days |
| 91 | 35 | 6.51% | 3.73% | +0.74% | 7.5% / 100% / 180 days |
| 180 | 29 | 4.53% | 4.62% | +0.28% | 7.5% / 100% / 180 days |
| 365 | 15 | 0.97% | 2.85% | −1.68% | 7.5% / 50% / no decay |

The December 14 gap of −5.89% activates none of these settings. The
matched selector lost to calendar at all horizons on 2025–26 origins.
There are no mature annual origins issued in 2026. Retain the 28-day
selector for prospective testing. Its threshold is sensitive to history.
The pandemic-filtered search with earlier history selects 2.5% for 28 days.

In `outputs_bias_backtest_20261217/`, `nested_matched_choices.csv` records
the setting at each cutoff. The live row is outside the backtest.
`nested_matched_ranking.csv` compares fixed settings retrospectively on
outer dates and records the final inner scores. Only `nested_matched.csv`
scores the rolling selector on the original matched grid. The clean and
extended files repeat selection separately with the historical filters below.

## Conditional bias corrections

Date: 2026-12-17. The combined rule was added on 2026-12-18.

The bias runner below also tests three separate rules against the same
calendar forecasts. Persistence applies half of the 84-day sales gap only
when the 28-, 56- and 84-day gaps have the same nonzero sign. Magnitude
requires an absolute 84-day gap of at least 5%. Decay starts at half the
gap on day one and halves every 84 days. Its reported adjustment is weighted
by forecast sales. The threshold and half-life were fixed before scoring.

The combined rule (`magnitude_decay`) applies decay only when the magnitude
threshold is met at issuance. Persistence is evaluated separately.

| Total WAPE | Origins | Calendar | Half gap | Persistence | Magnitude | Decay | Combined |
|---|---:|---:|---:|---:|---:|---:|---:|
| 28 days | 40 | 7.48% | 4.56% | 4.58% | 4.58% | 4.83% | 4.86% |
| 91 days | 35 | 6.51% | 3.55% | 3.49% | 3.46% | 4.29% | 4.29% |
| 180 days | 29 | 4.53% | 2.21% | 2.20% | 1.99% | 3.08% | 3.02% |
| 365 days | 15 | 0.97% | 2.49% | 2.37% | 2.00% | 1.06% | 0.91% |

Combined improved all 16 activated 91-day forecasts, but magnitude alone
reduced larger 2024 misses more. Across 2025–26 origins, combined reduced
180-day WAPE from 1.38% to 1.21%. Only four of 20 activated and two improved.
Annual WAPE for the same issue years rose from 0.79% to 0.99%, with no
mature 2026 annual forecasts. Keep the combined rule experimental.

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

Date: 2026-12-17.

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

Date: 2026-12-17.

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

Date: 2026-12-17.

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

Date: 2026-12-17.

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

Date: 2026-12-17.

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

Date: 2026-12-17. The study folder is dated 2026-12-15.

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

Date: 2026-12-17. The refresh folder is dated 2026-12-15.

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

## NeuralProphet screen and 365-day extension

Date: 2026-09-25.

The registered NeuralProphet screen completed 2026-09-25 on the same historical 28/91-day windows (`outputs_neuralprophet_screen_sep2026`). Standalone trend/seasonal NeuralProphet scored mean WAPE 0.07582/0.10664, and its 91-lag AR variant scored 0.12534/0.15595, at 28/91 days respectively. The fixed 75/25 naive/trend blend narrowly cleared the exploratory 28d gate: WAPE 0.05618 versus 0.05685 for the frozen naive/TimesFM blend, with smaller absolute bias and worst-window loss; retain it only for fresh confirmation. Its 91d WAPE was 0.06360 versus 0.06084 for naive/TimesFM. The additional frozen three-member naive/TimesFM/trend blend scored 0.05629 at 28d, also only diagnostic; all AR and 91d blends were rejected. Production defaults remain seasonal naive.

The requested 365d extension reused the same recipes on two approximately non-overlapping windows (`outputs_neuralprophet_365d_sep2026`). Mean WAPE was 0.08518 for seasonal naive, 0.07551 for the frozen naive/TimesFM blend, 0.12407 for standalone NeuralProphet trend and 0.23844 for standalone AR. Fixed 75/25 naive/NeuralProphet blends scored 0.08155 (trend) and 0.09409 (AR), both worse than naive/TimesFM. The trend standalone won the older window but failed the latest (0.15814 versus 0.06184 naive); AR lost both. This is evidence against these aggregate daily-sales recipes for annual forecasting, not a verdict on a differently configured team tool. Production defaults remain unchanged.

## Run inventory and artifact notes

Date: built up from 2026-06-10 to 2026-09-25. December run folders are named in the entries above.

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

## New-model screen: TiRex-2, TabPFN-TS and TabFM

Date: 2026-09-21.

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

## Challenger evidence scorecard

Date: 2026-09-17.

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

The daily source snapshot remains `latest_sls_aug.csv` through 2026-08-29 with SHA-256 `7639a348c80c4068cbebea18464a040525907121480102be0189bb3edd47399e`; rerunning the exact scorecard therefore adds no newer daily windows. The weekly refresh used the exact six-member pool recorded in `outputs_weekly_multifold_26w_trend_seasonal_pool/manifest.json`, no degraded models and no filled dates.

## Completed near-term items

Date: 2026-06-10 to 2026-09-17. Items 1-5 have no date of their own and were in the first commit on 2026-06-10. "Section 4" in item 10 is [New-unit opening analysis](model_usage_plan.md#4-new-unit-opening-analysis).

1. Done: extend phase 5 and phase 6 to support configurable horizons and package 180-day and 365-day outputs.
2. Done: add an opening scenario generator and counterfactual comparison utility.
3. Done: add a unit-level target preparation script for existing-unit and new-unit sales, pending unit-level input data.
4. Done: add a new-unit ramp-curve estimator, pending unit-level input data.
5. Done: add model cards for each production candidate, including intended use, validation horizon, and counterfactual suitability.
6. Done (2026-06-10): multi-fold nested final validation at 91 days (`run_multifold_final_validation.py`); seasonal naive won all 5 folds and is now the 91-day production recommendation.

Item 7 is still open and is in the [usage plan](model_usage_plan.md#near-term-improvements).

8. Done (2026-06-10): multi-fold nested validation at 28 days (6 non-overlapping folds, run_id `20260610T044622Z`); seasonal naive won 4 of 6 folds and is now the 28-day production recommendation, with Extra Trees retained as the opening-aware scenario model.
9. Done (2026-06-10): multi-fold nested validation at 180 days (5 folds, run_id `20260610T112337Z`) and 365 days (1 feasible fold, run_id `20260610T113121Z`); seasonal naive won everywhere and the long-horizon stacks were demoted to sensitivity comparators. Their earlier focused-run wins traced to weight-fitting windows overlapping the eval windows by ~5 and ~11 months.
10. Done (2026-06-10): `opening_info.csv` grew from 4 to 10 openings (2 with fully observed ramps, 3 planned after the current data end). The 28/91-day multifold runs were rerun with the new file (run_ids `20260610T124426Z`/`20260610T124857Z`): no verdict changed, and richer opening features slightly worsened the opening-aware ML models. The aggregate event study found per-unit lift unidentifiable (see the warning in section 4). The production forecast manifest now lists planned openings inside each forecast window as an explicit unquantified caveat.
11. Done (2026-07-09): multi-fold validation now audits and discloses missing-date filling. A fixed daily lag-364/lag-365 calendar blend was also tested and rejected at every horizon; no production model changed.
12. Done (2026-09-17): refreshed the exact registered weekly 26w trend/seasonal pool on `latest_sls_aug.csv`. The `pool_median` failed confirmation (WAPE 0.03658 vs 0.03511 for lag-365; 2/6 wins on heavily overlapping windows), so the weekly production default is unchanged.

## July 9 validation and data-quality updates

Date: 2026-07-09.

2026-07-09 validation and data-quality updates:

- A pre-registered fixed 50/50 daily blend of `seasonal_naive_lag_364` and `seasonal_naive_lag_365` was rejected. In the exact two-member pool, `pool_median` won 0/14 extended windows at 28/91/180 days and 0/1 at 365 days; mean WAPE losses versus lag 364 were +0.0720/+0.0685/+0.0620/+0.0719. Daily lag 365 shifts the weekday pattern, so retain it only inside the validated daily-to-weekly reaggregation workflow.
- `run_multifold_final_validation.py` now exposes `--missing-date-strategy`, writes `missing_sales_dates_audit.csv` when needed, and records the strategy, filled-day count, and an explicit unweighted-metrics warning in its manifest and run summary. Current retained validations had no filled dates.

## July 2 validation updates

Date: 2026-07-02. The note that the 26-week challenger failed its first refresh was added in September. The [December refresh](#december-refresh-and-interval-correction) supersedes the interval results in this entry.

2026-07-02 validation updates:

- Holiday-anchor-aware seasonal naive is rejected. Daily 180d was directionally better (mean WAPE diff -0.0024) but not significant (HAC p=0.409; block CI crossed zero); 28d/91d/365d lost. Weekly holiday-anchor reaggregation lost to `daily_reagg_seasonal_naive_lag_365` at all four horizons, with mean WAPE losses of about +0.0022 to +0.0025. Segment summaries show holiday-week gains offset by larger rest-week degradation.
- Interval `shrunken` mode is implemented for backtests and production packagers, but not adopted as default. k=10/30/60 did not meet weekly coverage gates, and wider global calibration windows reduced 80% weekly coverage. Keep `--interval-mode global --interval-windows 8`.
- `run_weekly_production_forecast.py` emits `challenger_26w_pool_median_trend_seasonal` with intervals. Its first refresh failed confirmation; retain it only as a diagnostic row.
- `run_forecast_monitor.py` appends relative-only realized WAPE, bias pct, interval coverage, final-vs-challenger verdicts, and CUSUM alarm state. The current local sales file ends at 2026-04-01, so the 2026-04-01-cutoff forecast package has no realized future rows yet.
- `run_residual_covariate_model.py` scored `residual_ridge_f1` and `residual_ridge_f1f2` across all daily and weekly horizons. Both are rejected: every mean WAPE diff versus the champion was positive, from +0.041 at daily 28d for F1F2 to +0.143 at weekly 52w for F1F2. The harness remains useful for future known-ahead promo covariates.

## Seasonal trend and averaging experiment

Date: 2026-06-25. The last bullet is from the September refresh.

Seasonal trend/averaging experiment added 2026-06-25:

- Added level-scaled seasonal naive (`seasonal_naive_scaled_lag_*`) and recency-weighted multi-year seasonal average (`seasonal_average_lag_*`) candidates at daily and weekly grains.
- Standalone scaled and multi-year candidates did not beat the current daily or weekly champions. The 4-week/full scaling was especially volatile; the 8-week damped scaling was closer but still worse than the simple seasonal champion.
- Daily seasonal-only `nested_inverse_wape_stack` is worth tracking as a challenger at 91 and 180 days: 91d mean WAPE 0.0748 vs 0.0757 for `seasonal_naive_lag_364` (3/5 wins), and 180d mean WAPE 0.0611 vs 0.0638 (4/5 wins). Keep `seasonal_naive_lag_364` as production because the 91d gain is tiny, 91/180 folds overlap, and production packaging is still benchmark-first.
- Weekly `pool_median` of the lag-365 reaggregation and seasonal trend variants barely edged standalone lag-365 at 26w (0.0348 vs 0.0352, 3/5 wins) and 52w (0.03469 vs 0.03471, 1/2 wins). Treat this as a long-horizon sensitivity read, not a default change, because those folds are heavily overlapping and the improvement is within noise. At 4w and 12w, standalone `daily_reagg_seasonal_naive_lag_365` remains best.
- The fixed 26w pool failed its September confirmation refresh: `pool_median` WAPE 0.03658 vs 0.03511 for standalone lag-365 across six newly matured windows, winning 2/6. Keep lag-365 as production and the packaged pool median as a diagnostic row only.

## Overlap-aware significance tests

Date: 2026-06-25.

Overlap-aware significance tests added 2026-06-25:

- Method: paired fold-window WAPE differences, Newey-West/HAC standard error with lag tied to the horizon/step overlap, and circular moving-block bootstrap with block length `ceil(horizon / grid_step)`. See `run_forecast_significance_tests.py` and `outputs_forecast_significance_tests`.
- Daily 180d `nested_inverse_wape_stack` vs `seasonal_naive_lag_364`: 14 extended nested windows, 11/14 wins, mean WAPE diff -0.00536, HAC p=0.147, block-bootstrap 95% CI [-0.01073, +0.00001]. Directionally useful, not statistically confirmed.
- Weekly 26w `pool_median` vs `daily_reagg_seasonal_naive_lag_365`: 14 extended nested windows, 12/14 wins, mean WAPE diff -0.00140, HAC p=0.017, block-bootstrap 95% CI [-0.00212, -0.00067]. This is the first overlap-adjusted evidence for a real weekly challenger, but the absolute gain is small and currently only validated at 26w.
- Weekly 26w `pool_median` vs native `seasonal_naive_lag_52`: 14/14 wins, mean WAPE diff -0.00294, HAC p=0.00046. Keep native weekly seasonal naive as benchmark only.

## Interval coverage backtest

Date: 2026-06-25. The [December refresh](#december-refresh-and-interval-correction) supersedes the interval results in this entry.

Interval coverage backtest added 2026-06-25:

- `run_interval_coverage_backtest.py` emulates production residual-quantile intervals using only prior cutoffs. Daily and weekly production scripts now support `--interval-mode global|segment`; default is `global` because global intervals had better overall coverage in backtest.
- Daily global interval coverage for `seasonal_naive_lag_364`: 80% coverage ranged 0.759-0.805 and 95% coverage ranged 0.941-0.962 across 28/91/180/365d. Segment conditioning improved daily holiday coverage at 180d (80% 0.654 -> 0.784; 95% 0.864 -> 0.941) but narrowed bands and reduced total 80% coverage at shorter horizons.
- Weekly global interval coverage for `daily_reagg_seasonal_naive_lag_365`: 80% coverage ranged 0.680-0.771 and 95% coverage ranged 0.880-0.959 across 4/12/26/52w. Segment conditioning badly undercovered 4w holiday rows (95% 0.471), so keep global weekly intervals as the default and use segment coverage as a diagnostic.

## Weekly-grain validation

Date: 2026-06-24, extended 2026-06-25.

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

## June 10 multi-fold validation and fold-count caveat

Date: 2026-06-10. The standing rules from the fold-count caveat are in the [usage plan](model_usage_plan.md#7-fold-counts-and-overlapping-windows).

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

Fold-count caveat:

- The latest 28/91 phase-1 and foundation reruns used 3 rolling cutoffs per horizon. Phase 3 stacking trained on the earlier aligned cutoff and evaluated on 2 held-out cutoffs. Phase 5 is a single final holdout window.
- The phase-3/phase-5 stack metrics are contaminated at every horizon: the weight-fitting windows overlap the evaluation windows by 19 days at 28d (fit cutoff 2026-02-23), 31 days at 91d (fit cutoff 2025-11-01), ~5 months at 180d (fit cutoff 2025-08-01), and ~11 months at 365d (fit cutoff 2025-02-01). Standalone models like `sklearn_extra_trees` have no weight fitting and are unaffected.
- The 2026-06-10 multi-fold nested validations (`run_multifold_final_validation.py`, weights refit per fold leak-free) supersede those numbers: `seasonal_naive_lag_364` won 4 of 6 folds at 28 days, all 5 folds at 91 and 180 days, and the single feasible fold at 365 days. The 91/180-day folds overlap (28-day steps), so they are not fully independent; the 28-day folds do not overlap; the 365-day result rests on 1 nested fold plus a 17-window parameter-free sweep.
- The latest 180/365 validation used 3 rolling cutoffs per horizon. This is intentionally underpowered.

## Model additions

Date: in the first commit on 2026-06-10. The last two bullets, on package versions, are from 2026-07-23.

Model additions in the latest rerun:

- StatsForecast `AutoARIMA`, `AutoETS`, `MSTL + AutoARIMA`, and `MSTL + AutoETS`.
- Chronos-Bolt small as a second foundation model beside TimesFM.
- Statsmodels `ExponentialSmoothing` and `SARIMAX` now run without fallback in the latest Statsmodels-fixed rerun. They did not improve the 28-day or 91-day production winners.
- Phase 4 was rerun with standalone `timesfm_2_5` included in interval calibration. Corrected 91-day standalone TimesFM coverage is 0.857 at the 80% level and 0.945 at the 95% level; the 91-day production stack coverage remains 0.857 at 80% and 0.956 at 95%.
- TimesFM is pinned to package `2.0.2`, which fixes short-horizon axis slicing and Hugging Face loading from the `2.0.0` package. The loader explicitly disables its newly effective `torch.compile` path so request startup latency remains predictable.
- Direct dependency pins for `timesfm==2.0.2`, `huggingface-hub==0.35.3`, and `httpx==0.27.2` keep TimesFM and Chronos loading reproducible in the project venv.
