# Service continuation and the elementary action menu

Scientific specification for the archived exploratory analysis.
This record is not a new preregistration. The original
document digest and the current specification digest are recorded in
`provenance/specification_lineage.csv`.

Date: 26 November 2026. The comparison set was specified after the earlier gate results were known.
It is an exploratory correction of the comparison set, not a prospective
specification or an independent holdout. Earlier fits and reference results
remain unchanged.

The stated additive loss penalizes a delivered transient first alert by cT
and a suppressed persistent first alert by cP. It imposes no minimum service
coverage or contractual continuation requirement. A service owner can therefore
choose to forward all first alerts or disable their output before the quarter
starts. The latter action uses no predictor. It must accompany comparisons
between gates starting at minutes five and ten. Continued delivery of earlier
alerts is a restriction on those gates, not a restriction on the owner's
technology choice.

The service comparison includes:

1. Add whole-service suppression to the nine previously recorded policies,
   retaining both learners, parsers, orderings and all eight penalty ratios.
   Recompute the simultaneous family over every pair of the ten policies,
   using the original 12,000 paired circular-day resamples and both block
   lengths. Fit no new model and use no outcome after October 2026.
2. Evaluate all fixed clock cutoffs from bins 1 through 14, forwarding and
   whole-service suppression on the common 29,003-quarter history. Identify
   the exact elementary frontier over all nonnegative penalty ratios. Its
   empirical construction is descriptive and does not estimate an optimal
   future policy.
3. Derive the attainable oracle ceiling relative to forwarding and whole-service
   suppression. Establish full-calendar exclusion thresholds by optimizing
   persistent first events divided by transient events emitted before the
   candidate's deadline, preserving known observations and shared quarter
   endpoints. Verify optimizing completions and short exhaustive examples.
4. Inspect the entire fixed-score penalty range without refitting. Any best
   ratio or positive interval found this way is selected on the evaluation
   outcomes and will be descriptive, without a confirmatory claim.
5. Retain the earlier restricted comparisons with their comparison sets
   identified explicitly.

Costs are measured over the same evaluation history. The zero-cost illustration
is conditional. If disabling the service has a contractual cost or is infeasible,
that restriction must be documented separately. It will not be introduced
retrospectively to favor an evaluated model.
