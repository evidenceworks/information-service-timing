# Threshold and receipt-clock coverage of service exclusion

Scientific specification for the archived exploratory analysis.
This record is not a new preregistration. The original
document digest and the current specification digest are recorded in
`provenance/specification_lineage.csv`.

Status: exploratory extension following inspection of the 100 EUR/MWh service comparison. All observations end on October 31, 2026. No model is fitted and no prospective outcomes are accessed.

Purpose: determine whether the service-withdrawal exclusion at 100 EUR/MWh extends to every threshold in the released detector, including the one-minute receipt sensitivity already used in the study. Retain every result, including weaker exclusions, failures of joint attainment and cases without a finite threshold.

Design: thresholds 0 (downward), 100, 150, 200, 300, 500 and 1000 (upward); predictor input cutoffs 5 and 10; extra receipt lags 0 and 1; score-first and event-first ordering. This gives 56 settings. Every setting covers the complete 29,184-quarter calendar. At lag l, usable bins are 1 through 14-l, the initial predecessor is the corresponding last readable bin of December 31, and predictor availability is input cutoff+l. The first-event rule and no-retry restriction stay fixed. Known signs and validated outcome sides are preserved; missing signs and outcomes are jointly completed with shared endpoints.

Calculate the maximum ratio NP/ET over coherent histories using exact integer/rational optimization. Verify each attaining completion, check the separate maxima NP and minima ET and report whether the ratio witness attains them jointly. Only a verified joint witness supports the simple sharp weighted ceiling for all nonnegative penalties. Retain complete-history counts alongside full-calendar bounds. Compare the four existing 100/zero-lag settings exactly with the earlier 100 EUR/MWh calculation and compare cohort/event totals with the existing independent event replay.

Independence: reconstruct transitions separately by enumeration of all missing signs for each observed local pattern; compare an independently coded chronological optimizer against the production transition-DP results. Verify endpoint optimality by an exact maximum-weight flow at the returned rational threshold, with residual zero, and direct replay of exported witness strings. No simultaneous sampling claim is assigned to identification bounds.

Interpretation: penalties are common within each class and threshold setting, withdrawal is free for ratio displays and candidate cost is nonnegative. Threshold settings overlap and are assessed separately. No common completion, common cost valuation or preferred threshold across settings is assumed. Receipt clocks remain stipulated, not authenticated customer timestamps.
