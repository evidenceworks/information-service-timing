# Data dictionary

## Observations

Elia ODS133, ODS134 and ODS136 supply minute indications, validated quarter-hour outcomes and official system-imbalance forecasts. The analytical panel covers May 23, 2024 through October 31, 2026. Evaluation periods are October–December 2024, July–December 2025 and January–October 2026. All times are UTC. Source timestamps describe nominal availability; historical client receipt times are unobserved.

## Files

| Location | Content |
| --- | --- |
| `data/quarters.csv.gz` | Aligned source fields and derived predictors |
| `data/relative_timing.csv.gz` | Earlier-price six-configuration comparison, 53,791 quarters across evaluation periods |
| `data/prior_*_predictions.csv.gz` | Earlier-calibrated price-screening scores and actions under two decimal parsers |
| `data/d*_i*_f*.csv.gz` | Rolling-model predictions; D is the decision minute, I the indication minute and F the forecast cutoff |
| `data/physical_scores.csv.gz` | Final system-imbalance sign predictions and price selections |
| `data/full_product.csv.gz` | Complete forecast-product comparison |
| `data/archive_decisions.csv.gz` | Historical policy scores, outcomes and selections |
| `data/acquisition_masks.csv.gz` | Matched-call allocations and selection indicators |
| `extensions/current_reference/` | Matched minute-eight and minute-ten price tasks |
| `extensions/parser_sensitivity/` | Independently fitted decimal-parsing comparison |
| `extensions/additional_comparators/` | Full forecast, price-only and source-quality-status comparisons |
| `extensions/retention_sensitivity/` | Monthly retention budgets from 50% to 90% |
| `extensions/concentration_sensitivity/` | Capped loss, extremes, omitted months and influential days |
| `extensions/operational/` | Price-category decisions and stored category probabilities |
| `extensions/scene_timing/` | Released first-crossing detector, archived inputs and replay |
| `extensions/decision_timing/` | Alert histories, gates, service alternatives and calendar bounds |
| `extensions/calendar_quality/` | Archived-sign, missing-reception and unresolved-quality scenarios |

## Variables and configurations

`quarter` is the UTC interval start. Numerical suffixes identify the local minute or exclusive forecast cutoff.

| Fields | Meaning | Unit |
| --- | --- | --- |
| `price`, `gap`, `range` | Price indication, absolute quote gap and preceding three-minute price range | EUR/MWh |
| `si`, `momentum`, `delta`, `ace` | Cumulative system imbalance, recent movement, last-minute change and area control error | MW |
| `gapmove` | Change in quote gap | EUR/MWh |
| `short8`, `short10` and other `short` fields with a minute suffix | Sum of the three negative system-imbalance forecast bins | Probability |
| `deep_short`, `deep_long` with a minute suffix | Outer-bin forecast probabilities | Probability |
| `bin0`–`bin5`, `point_si` | Six forecast bins and the published point forecast | Probability; MW |
| `age` with a minute suffix | Nominal forecast age | Seconds |
| `state`, `status` with a minute suffix | Forecast usability and source quality | Category |
| `final_price`, `final_si`, `final_status`, `end_si` | Validated price, validated system imbalance, outcome status and last cumulative-minute imbalance | EUR/MWh; MW; category; MW |

Missing values remain missing. In `relative_timing.csv.gz` and `physical_scores.csv.gz`, the unsuffixed `short` is the observed indicator that final system imbalance is nonpositive. In the broader rolling-model files, `short` is the forecast probability.

The six labels `t8f0`, `t8f8`, `t8f10`, `t10f0`, `t10f8` and `t10f10` cross telemetry through minute 8 or 10 with no forecast or a forecast calculated strictly before minute 8 or 10. Every configuration in the earlier-price comparison predicts the minute-eight indication's absolute discrepancy from settlement. The matched tasks separately predict discrepancies for the minute-eight and minute-ten indications, holding price features fixed within each task.

`p_` denotes sign or event probability, `r_` predicted price discrepancy and `k_` a monthly retention indicator. `rank_` selects an equal number retrospectively within each month. `prior_` applies an earlier calibration threshold; `risk15_` applies an expected-loss cutoff of 15 EUR/MWh. Positive contrasts favor the named information change. Field-level definitions are in [data_dictionary.csv](data_dictionary.csv) and the dictionaries for [matched tasks](extensions/current_reference/data_dictionary.csv), [parser sensitivity](extensions/parser_sensitivity/data_dictionary.csv), [retention](extensions/retention_sensitivity/data_dictionary.csv) and [concentration](extensions/concentration_sensitivity/data_dictionary.csv).

In the broader models, `loss` is absolute price discrepancy, `flip` indicates an observed sign change and `usable` is forecast availability. `boundary` is quote gap divided by one plus absolute system imbalance; `money` is predicted sign-change probability times quote gap. `path_all` uses all scorable local training observations; `path0` and `path1` are matched local and augmented models with a shared fallback. `compact*` uses fewer local variables and `path6` adds outer-bin probabilities. `short_reconstructed` predicts the supplied forecast probability. `b0/1` are sign-change probabilities; `s00/s01` and `s10/s11` are conditional stay/switch severities without/with the forecast. `mixAB` combines probability variant A and severity variant B. `query_*` records earlier-calibrated acquisition and `keep_*` a retrospective selection. `bins` uses the complete probability vector; `bins_point` also includes the point forecast.

## Populations

The 2026 earlier-price cohort contains 28,204 quarters. The matched-task cohort contains 28,202 because two quarters lack a required minute-ten range. At monthly 70% retention it retains 19,741 observations. Matched tasks share training, calibration and test observations, with task-specific price features and targets.

Alert populations depend on the required observations and deadline. The broad complete-history cohort contains 29,003 quarters; calendar bounds cover all 29,184 quarters in January–October 2026. The primary completion set fixes every finite archived threshold sign. Separate sensitivities allow nonreceipt of already missing readings or unresolved signs for finite readings marked `DataIssue`. The joint sensitivity combines these uncertainty sets. Their definitions and interpretation are in [Methods](methods.md#coherent-calendar-completions).

## Source records

The [source ledger](provenance/source_snapshots.csv) records source identities, locators, retrieval queries, record counts, uncompressed-body hashes, local availability and compressed-file hashes. Eighty response bodies are supplied under `source_snapshots/`; ten entries in the 2024 ledger are unavailable. A current response to a retrieval query may differ from the archived body. The hashes establish archive integrity, not historical client receipt.

The 2025–2026 panel can be reconstructed from 66 bodies, covering all training, calibration and evaluation observations of the matched tasks. Reconstruction compares 64,224 quarter-hour rows and 72 fields, including missingness. Default evaluation uses 33 bodies for event reconstruction and quality sensitivity. The [reproduction guide](documentation/reproduce.md#source-reconstruction) gives the reconstruction command.
