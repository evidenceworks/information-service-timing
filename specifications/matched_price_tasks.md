# Target-specific matched factorial extension

Scientific specification for the archived exploratory analysis.
This record is not a new preregistration. The original
document digest and the current specification digest are recorded in
`provenance/specification_lineage.csv`.

The historical design was recorded before the target-specific refits, after the earlier outcomes were known. It estimates each price task separately on shared rows; transporting older-task selections would answer a different question. This is an exploratory fixed-learner comparison.

## Fixed design

Use only the supplied Elia quarter panel, with observations ending in October 2026. Do not access later outcomes, original frozen estimators or any unpublished source. Original data, scores, results and protocols remain unchanged.

Compare two tasks on identical training, calibration and test observations: screening P8 with gap8/range8/abs(P8), and screening P10 with gap10/range10/abs(P10). Cross each task with local physical summaries through h8/h10 and official forecast cutoffs f0/f8/f10. All six cells within a task share the task's price indication and price features. Both tasks use the same common complete-case row set requiring all earlier factorial fields and the P10 price, gap and range. This excludes two 2026 rows lacking the P10 recent range; report exact resulting counts rather than carrying over original budgets.

Retain the source estimator: histogram gradient boosting, squared-error loss, 80 iterations, learning rate .06, 12 leaves, minimum 50 observations per leaf, L2=1, early stopping disabled, random_state=2511. Physical features are asinh(SI/50), asinh(momentum/50), asinh(ACE/50); enabled forecast feature is clipped log odds (clip .001/.999). Price-feature targets follow the task. No hyperparameter tuning, model selection or external workflow is introduced.

Evaluate January through October 2026. For each test month T, C=T minus one calendar month, train on [C-180 days,C-30 days), calibrate on [C-30 days,C). These are the original chronological windows. Fit separately for both tasks and all six cells using the identical shared rows in each window. Use the source code's default pandas decimal parser, documenting the runtime. Preserve the known original parser sensitivity; this extension is not prospective or an independent sample.

## Predefined policies and contrasts

1. Monthly retrospective rank retains round(.7*n) rows, later timestamp tie preference. Evaluate retained absolute discrepancy with exact equal counts per month.
2. Prior-calibrated rule retains risk <= its own calibration 70th percentile. Report achieved coverage, retained MAE and per-eligible loss with penalty 15.
3. Risk <=15 rule evaluates per-eligible loss with penalty 15.

Report all six cell levels, absolute forecast-addition gains at old and current telemetry, the paired difference between those gains, update-only interaction, local refresh alone and refresh-versus-augmentation. For rank and prior MAE, recompute each cell's selected denominator within each paired resampling draw. For common-penalty loss use the full cohort denominator. Use 12,000 circular seven-UTC-calendar-day resamples, seed 260112; same sampled days across every cell and both tasks. Report the P10-minus-P8 paired interaction difference. Retain all unfavorable and zero-spanning intervals. Include accepted extreme losses >100 as descriptive counts, without using them to choose a model.

The key distinction is task-specific re-estimation versus transport of unchanged P8 decisions. Even a strong P10 result remains a post-discovery fixed-learner benchmark, not evidence of actual institutional adoption, receipt-time availability, investment return or unrestricted optimal value of information.
