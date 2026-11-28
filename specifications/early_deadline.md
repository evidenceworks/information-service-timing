# Earlier use of the existing feed

Scientific specification for the archived exploratory analysis.
This record is not a new preregistration. The original
document digest and the current specification digest are recorded in
`provenance/specification_lineage.csv`.

**Specification fixed before fitting this extension on 26 November 2026.**

The January–October 2026 outcomes have already informed the study. This is a
new exploratory comparison, not a prospective registration or independent
validation. Minute five is chosen to evaluate the already identified open
opportunity earlier in the same quarter. It is not selected by a search over
new fitted-model performance. The original prospective protocol is untouched.

## Question and service

Does using the existing price and physical feed at nominal minute five improve
the recorded first-alert service relative to minute ten, after comparing with
simple output rules at **both** deadlines? The focal event is the original
first upward crossing of 100 EUR/MWh. A persistent event has validated final
price strictly above 100. Earlier emitted events stand; every original first
event has one opportunity for suppression, without deferral or retry.

This extension uses the nominal bin-end clock only. Both same-time orderings
are retained: score-first allows suppression when the first-event bin is at
least the deadline; event-first requires a strictly later bin. Both deadlines
are evaluated with the same event history. The study's separately reported
extra-one-minute clock sensitivities remain unchanged.

## Population and source availability

One common January–October 2026 evaluation cohort requires:

1. Complete readable price bins 1–14 and a usable preceding bin-14 price;
2. A validated finite final price;
3. Finite price and local predictors specified below at **both** minutes 5 and
   10.

There is no forecast-availability requirement. The two numeric parsers must
give identical eligible quarter keys. All actions, learners, deadline
comparisons and ratios use that cohort, including quarters without an event.
Complete future histories and final outcomes define retrospective evaluation
eligibility, not information assumed available to a user or supplied as a
predictor. A crosswalk to the original forecast-complete matched cohort is
retained so differences from the old minute-ten diagnostic are transparent.

Earlier fitting cases use the same common-feature and complete-history
requirements in the archived 2025–2026 panel. The pre-existing source
reconstruction builds minute-5 as well as minute-10 fields. Source reconstruction has authenticated the 23 minute-response bodies covering December
2024 through October 2026 and checked price, quote gap, three-bin range, system
imbalance, area control error and momentum at minutes 5, 8 and 10 exactly
against the saved panel. No observation after October 2026 is used.

## Predictors and chronological fitting

At deadline d in {5, 10}, the price-only arm contains price at d, its absolute
value, absolute marginal-quote gap, price range over bins d−2 through d, and
absolute distance from 100. The current-local arm adds arcsinh(x/50) for system
imbalance, area control error and the existing momentum statistic
(d−2)(SI_d−SI_(d−2))/2. The predictor order follows the prior diagnostic:
price, absolute price, quote gap, range, distance, system imbalance, momentum,
area control error. Neither future prices, first-event bin nor final outcomes
enter predictors. No forecast fields or new hyperparameters are added.

For test month T, let C = T minus one calendar month. Fit on
[C−180 days, C−30 days). Within that window, use first crossings at or after d.
The two feature arms share all training cases at a given deadline. Different
deadlines have their own still-open event training populations. The following
calibration window is unused for fitting or tuning.

The same probability fits serve both timestamp orderings. Event-first is a
strict-order sensitivity using unchanged scores, as in the prior persistence
diagnostic; it is not a separately trained strict-event population.

Both prior learners and numeric parsers are retained:

- Histogram gradient boosting: 80 iterations, 12 maximum leaves, minimum 50
  observations per leaf, L2 regularization 1, learning rate 0.06, early
  stopping disabled, random seed 2511.
- Standardized logistic regression: C=1, maximum 500 iterations, default
  optimizer and no class weighting.
- Ordinary and round-trip parsing, ten chronological monthly fits.

This gives 2 deadlines × 2 feature arms × 2 learners × 2 parsers × 10 months =
**160 fits**. Both deadlines are refitted on the new common population. A
single-class training window uses its empirical persistence frequency and is
flagged. The same earlier-event empirical frequency is retained as a simple
comparator at each deadline, requiring no extra model fit. No model or ratio
is selected by the evaluation results.

## Actions and valuations

Nine actions are evaluated in every learner/parser/ordering/ratio context:

- Forward every original first event;
- Suppress every still-open event at minute 5;
- Suppress every still-open event at minute 10;
- Use earlier-event persistence frequency at minute 5 or minute 10;
- Use price-only or current-local persistence probabilities at minute 5 or
  minute 10.

A fitted or historical-frequency gate forwards an eligible event when
p ≥ r/(1+r), with ties favoring forwarding. Earlier events are always
forwarded. The eight ratios are the existing 1, 4, 10, 14, 16, 20, 25 and 50;
c_P=1 and all incremental costs are zero in the reported grid. These are
illustrative consequence valuations, not observed monetary prices. The
calculator may evaluate other user-specified nonnegative penalties and costs
from the same probabilities. If both penalties are zero, it forwards by
convention; if c_P=0, use the direct probability/cost comparison and omit an
undefined ratio.

Report each action's suppressed transient/persistent counts, delivered counts,
gain over forwarding, gain over the best of the three elementary actions and
gain over the best of the five simple actions including historical frequency.
The complete family retains unfavorable and zero results. Report probability
quality, event and no-event counts and every fitting window.

## Paired uncertainty and the entire comparison family

Use 12,000 paired circular calendar-day draws over all 304 UTC days, with block
lengths 7 and 14 and seeds **261126440 + block length**. Every draw uses the same
days for all deadlines, feature arms, learners, parsers, orderings and ratios.
Recompute the eligible-quarter denominator. Probabilities and ratio-specific
actions remain fixed.

The simultaneous family contains every unordered pair among the nine actions
within every context: 36 pairs × 8 ratios × 2 learners × 2 parsers × 2
orderings = **2,304 contrasts**. A centered maximum-standardized-deviation
critical value supplies a 95% simultaneous interval for the entire family,
separately for each block-length sensitivity. Also retain pointwise percentile
intervals. Pair orientation is explicit; reversing a contrast negates and
reverses its interval. A candidate's claim to improve on all elementary or
simple rules requires favorable comparisons with every applicable comparator.
The family contains the honest early-versus-late and local-versus-price-only
contrasts, with no subsequent ratio selection removed from adjustment.

Use r=20 as a compact illustration, report both learners and retain all
ratios in the accompanying tables. No strongest-looking outcome determines the specification or primary
scientific conclusion. Conditional intervals cover neither model-fitting nor
specification-selection uncertainty, and do not validate a deployment choice
prospectively.

## Ceiling relative to both timing alternatives

For candidate deadline d and the same recorded history, the gain over the best
free elementary action among forwarding and all-open suppression at s∈{5,10}
is at most

c_T A_T(d) − max{0, c_T A_T(5) − c_P A_P(5),
                  c_T A_T(10) − c_P A_P(10)} − C_j.

This follows by replacing the candidate's gain by c_T A_T(d)−C_j before
subtracting the elementary envelope. Perfect discrimination within d's open
set attains that candidate-class ceiling. For a later candidate it can be
negative: an earlier simple rule may improve outputs that the later candidate
can no longer change. Restricting the elementary set to the candidate's own
deadline gives the existing min(c_T A_T, c_P A_P)−C_j bound. This argument
concerns one fixed complete history and introduces no new claim of joint
missing-history attainability.

## Outputs and interpretation

Retain the plan digest, input digests, source-availability receipt, fitted
probabilities, training membership and windows, per-event actions, daily
counts, aggregate tables, all paired intervals, complete comparison decisions
and a straightforward calculator view of the saved event probabilities. A
single command can refit and evaluate; a saved-probability command can replay
the evaluation without refitting. Existing outputs are never overwritten.

The new design compares usable technology configurations at different
deadlines. It changes information vintage and the event population used for
training together. It does not identify the isolated causal effect of moving
a clock, authenticate historical customer receipt, observe user benefits or
estimate organizational implementation costs.
