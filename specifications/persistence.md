# Persistence-specific diagnostic

Scientific specification for the archived exploratory analysis.
This record is not a new preregistration. The original
document digest and the current specification digest are recorded in
`provenance/specification_lineage.csv`.

Fixed before fitting this diagnostic on 26 November 2026. The study is exploratory and the January–October 2026 outcomes have already informed earlier analyses. This record fixes implementation choices for the diagnostic; it is not a prospective registration.

## Question

Does training directly for persistence among still-unissued first crossings change the conclusion drawn from transferring a price-discrepancy gate? The timing ceiling and existing scores remain unchanged.

## Design

- One focal threshold: upward crossing of 100 EUR/MWh, the existing timing example. No threshold search.
- Primary observation rule: complete quarter histories through bin 14, a usable predecessor and a first crossing at or after bin 10. Final validated price greater than 100 defines persistence.
- Training uses the same mature rolling dates as the manuscript: for test month T, C=T minus one calendar month; training from C minus 180 days to C minus 30 days, with the existing following calibration window left unused for fitting. Only historical eligible first crossings enter training. All seven information configurations use identical rows.
- Available predictors are fixed minute-10 price, absolute price, quote gap, recent price range and distance from 100; local physical predictors at minute 8 or 10 and forecast features are identical to the seven configurations already evaluated. No price reading after bin 10, first-event minute or final outcome enters predictors.
- Two learners, with the existing category-model settings: histogram gradient boosting (80 iterations, 12 maximum leaves, minimum leaf size 50, L2 penalty 1, learning rate 0.06, no early stopping, seed 2511) and standardized logistic regression (C=1, maximum 500 iterations).
- Both default and round-trip numeric parsing are retained. There is no hyperparameter search or test-set calibration. Single-class training windows use their empirical frequency and are flagged.
- An intercept-only empirical persistence frequency uses the same training events and supplies a sequentially available comparator without added predictors. Forwarding, suppression of every eligible event and the price-only model are also retained.
- Penalty ratios r=cT/cP are 1, 4, 10, 14, 16, 20, 25 and 50 with cP=1 and incremental costs zero. A fitted gate forwards when predicted persistence is at least r/(1+r); equality favors forwarding. These are illustrative assumptions, not measured costs. Each ratio defines its own action rule.
- Evaluation uses the existing matched first-event records. Primary context is bin-end availability with score-first ordering. Event-first ordering and the extra-one-minute clock apply the same probabilities without refitting.
- Save all individual probabilities, training event membership, class counts, dates, model settings, predictions, actions and adverse results. Do not select a winning model for the main claim by its evaluation loss.
- Report paired seven- and fourteen-day circular bootstrap comparisons conditional on fitted probabilities and actions. A simultaneous interval family compares the six non-price configurations with price-only over all eight ratios, two learners and two parsing variants within each clock/order context. It covers neither model-selection uncertainty nor generalization to a new operator.

This analysis addresses target mismatch. It cannot provide prospective validation, measured user benefits or organizational implementation costs.
