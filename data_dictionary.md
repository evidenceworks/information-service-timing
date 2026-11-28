# Data and methods

## Observations

Elia ODS133, ODS134 and ODS136 supply minute indications, validated quarter-hour outcomes and official system-imbalance forecasts. The analytical panel covers May 23, 2024 through October 31, 2026. Evaluation periods are October–December 2024, July–December 2025 and January–October 2026. All times are UTC. Source timestamps describe nominal availability; historical client receipt times are unobserved.

| Location | Content |
| --- | --- |
| `data/quarters.csv.gz` | Aligned source fields and derived predictors |
| `data/relative_timing.csv.gz` | Earlier-price six-configuration comparison, 53,791 quarters across evaluation periods |
| `data/prior_*_predictions.csv.gz` | Earlier-calibrated price-screening scores and actions under two decimal parsers |
| `data/d*_i*_f*.csv.gz` | Broader rolling-model predictions, with decision minute D, indication minute I and forecast cutoff F |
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

`quarter` is the UTC interval start. `price`, `gap` and `range` are the indication, absolute quote gap and preceding three-minute price range, in EUR/MWh. `si`, `momentum`, `delta` and `ace` are cumulative system imbalance, recent movement, last-minute change and area control error, in MW. `gapmove` is the change in quote gap, in EUR/MWh. Numerical suffixes identify the local minute or exclusive forecast cutoff.

`short` sums the three negative system-imbalance forecast bins. `deep_short` and `deep_long` are the outer-bin probabilities, `bin0`–`bin5` are the six bins, `point_si` is the published point forecast and `age` is nominal forecast age in seconds. `state` describes forecast usability and `status` records source quality. `final_price`, `final_si`, `final_status` and `end_si` identify validated quarter-hour outcomes and the last cumulative-minute value. Missing values remain missing.

The labels `t8f0`, `t8f8`, `t8f10`, `t10f0`, `t10f8` and `t10f10` cross telemetry through minute 8 or 10 with no forecast or a forecast calculated strictly before minute 8 or 10. In the earlier-price comparison, every configuration predicts the minute-eight indication's absolute discrepancy from settlement. The matched-task experiment separately predicts discrepancies for the minute-eight and minute-ten indications, holding price features fixed within each task.

`p_` denotes sign or event probability, `r_` predicted price discrepancy and `k_` a monthly retention indicator. `rank_` selects an equal number retrospectively within each month. `prior_` applies an earlier calibration threshold; `risk15_` applies a direct expected-loss cutoff of 15 EUR/MWh. Positive contrasts favor the named information change. Detailed field definitions are in [data_dictionary.csv](data_dictionary.csv) and the extension-specific dictionaries.

In the broader models, `loss` is absolute price discrepancy, `flip` indicates an observed sign change and `usable` is forecast availability. `boundary` is quote gap divided by one plus absolute system imbalance; `money` is predicted sign-change probability times quote gap. `path_all` uses all scorable local training observations; `path0` and `path1` are matched local and augmented models with a shared fallback. `compact*` uses fewer local variables and `path6` adds outer-bin probabilities. `short_reconstructed` predicts the supplied forecast probability. `b0/1` are sign-change probabilities; `s00/s01` and `s10/s11` are conditional stay/switch severities without/with the forecast. `mixAB` combines probability variant A and severity variant B. `query_*` records earlier-calibrated acquisition, `keep_*` a retrospective selection and `bins`/`bins_point` the complete probability vector with/without the point forecast.

## Populations and uncertainty

The original 2026 earlier-price cohort contains 28,204 quarters. The matched-task cohort contains 28,202 because two quarters lack a required minute-ten range. At monthly 70% retention it retains 19,741 observations. Matched tasks share training, calibration and test observations, with task-specific price features and targets.

Alert populations depend on the required observations and deadline. The broad complete-history cohort contains 29,003 quarters; calendar bounds cover all 29,184 quarters in January–October 2026. The primary completion set fixes every finite archived threshold sign. Two separate sensitivities allow nonreceipt of already missing readings or unresolved signs for finite readings marked `DataIssue`. These are distinct uncertainty sets. Their joint sensitivity, supplied separately in `extensions/calendar_quality/combined/combined_results.csv`, has the same 56 extreme count pairs as the quality-sign sensitivity alone. A `DataIssue` flag identifies uncertainty in publication or calculation, rather than demonstrating that every flagged numeric indication is wrong.

Paired block resampling conditions on the fitted scores and resulting actions. Unless a table identifies a simultaneous family, intervals are pointwise. Refitting uncertainty and realized organizational costs are outside these comparisons. Event penalties and implementation costs share a specified consequence scale; they are inputs to an appraisal, not observed financial benefits. A positive upper bound indicates room for improvement, without establishing that an available predictor achieves it.

## Source reconstruction

`provenance/source_snapshots.csv` is the consolidated source ledger: original source identities, locators, record counts and uncompressed-body hashes; official retrieval queries; local availability; and compressed-file hashes. A retrieval query is not evidence that the current provider response matches the archived body. Eighty archived response bodies are supplied under `source_snapshots/`; ten entries in the 2024 source ledger are unavailable. The 2025–2026 panel can be reconstructed from 66 bodies, including all training, calibration and evaluation observations of the matched-task experiment:

```sh
python -B extensions/source_access/reconstruct_from_snapshots.py \
  --months 2025-01:2026-10 --output-dir outputs/source_reconstruction
```

This compares 64,224 quarter-hour rows and 72 fields, including missingness, with the analytical panel. The default evaluation uses 33 source bodies for event reconstruction and quality sensitivity. Colab retrieves those bodies along with scientific code, analytical inputs and references. The remaining bodies support optional panel reconstruction. Source identity establishes archive integrity; it does not establish historical client receipt.

## Model fitting

The default `reproduce.py` evaluates stored predictions and regenerates result tables. Install `requirements-refit.txt` for fitting. Run historical fitting programs in a separate repository copy because some write analytical outputs:

```sh
python code/relative_timing.py
python code/models.py
python code/physical.py
python code/full_product.py
```

The task-specific programs accept separate output directories:

```sh
python -B code/refit_thresholds.py default outputs/refit_default
python -B code/refit_thresholds.py roundtrip outputs/refit_roundtrip
python -B extensions/current_reference/matched_target_refit.py . outputs/refit_matched
python -B extensions/parser_sensitivity/independent_matched_refits.py . outputs/refit_parser
python -B reproduce.py --refit-persistence --output-dir outputs/refit_persistence
```

The last command refits 280 minute-ten and 160 earlier-deadline persistence models and evaluates their decisions. Other category and full-product fitting programs remain alongside their declared inputs and fixed design records. Those records identify exploratory analyses undertaken after earlier outcomes were known; they are not prospective registrations. The protected prospective experiment is separate and is never executed by these commands.

The original estimation environment used pandas 3.0.1, NumPy 2.3.5 and scikit-learn 1.8.0. The documented parsing sensitivity used pandas 2.2.3 with the same NumPy and scikit-learn versions. Stored-score evaluation uses the pinned evaluation requirements. Exact tree predictions can depend on decimal parsing and numerical-library versions.

## Result verification

Scientific schemas, keys and numerical values are compared with the released references. Code, input and fixed-specification changes require deliberate regeneration with `python code/build_manifest.py --write`; the notebook manifest digest must then be updated. General prose and notebook configuration are excluded from the manifest. The two prior-threshold monthly tables contain fitting metadata unavailable during stored-score evaluation; only their explicitly declared training-count, calibration-count, window-end and estimator-version columns are excluded from that comparison. Other scientific columns remain required. Generated files belong under `outputs/` or outside the repository.

The [alert-service methods](methods.md) collect the opportunity bounds, service comparison and coherent-calendar construction.

## Figures and result mappings

```sh
python -m pip install -r requirements-figures.txt
python -B code/generate_figures.py --output-dir outputs/figures
```

The six individual entry points are `figure_timing_design.py`, `figure_matched_tasks.py`, `figure_decision_opportunity.py`, `figure_service.py`, `figure_paired_gains.py` and `figure_historical_interactions.py`, all under `code/`. They call `figure_common.py` and export vector PDF/SVG, a 350 dpi PNG and TIFF at 1,000 dpi (1,200 dpi for Figure 4). Filtered plotting inputs are written beside the figures. Rendering uses an installed serif font; source values are unchanged.

The current display numbering is defined in `documentation/results_index.csv` and `documentation/supplementary_results_index.csv`. Historical CSV filenames are stable identifiers, not current display numbers. In particular, `reference/Figure_2_Paired_Gains.csv` supplies Figure S1 and `reference/Figure_3_Historical_Interactions.csv` supplies Figure S2. The latter contains the interaction I, with seven-day and whole-month resampling intervals, rather than two separately plotted addition gains.

## Specification and input lineage

`specifications/` contains scientific settings for the archived exploratory analyses. `provenance/specification_lineage.csv` retains the original document path and SHA-256 alongside each current specification path and SHA-256. Existing fit receipts retain the historical digest. The earlier-deadline evaluation checks the panel and history digests directly, then validates the stored plan digest against this lineage and authenticates the current specification separately. It writes `early_input_lineage.json` with both roles. A new fit records the current specification digest; no current text is presented as an unchanged preregistration.

The 160-fit earlier-deadline specification and the 280-fit original persistence specification use different eligible training populations. The evaluation command reuses all fitted probabilities. It cannot establish fitting uncertainty, prospective performance or an isolated causal effect of changing the deadline.

The fixed-policy category comparison can also be replayed from local inputs without the historical study archive:

```sh
python -B extensions/operational/pilot/pilot.py --output-dir outputs/category_fixed_policy
```

## Historical reported results

`reference/historical_native_budget_levels.csv` preserves eleven earlier native-budget levels at the six-decimal precision of their historical table. The compact and expanded local/augmented pairs reconcile to the saved native-budget decisions. The seven initial baseline score vectors are absent from the supplied inputs, so those rows are preserved as reported results rather than claimed as regenerated estimates. Their provenance is in `documentation/historical_native_budget_provenance.json`; this CSV is outside the 171 regenerated numerical outputs.
