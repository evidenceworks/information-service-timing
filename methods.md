# Alert-service bounds

## Evaluation scope

The analyses are retrospective and use outcomes through October 31, 2026. Their [scientific specifications](specifications/) describe exploratory analyses designed after earlier outcomes were known. Source timestamps establish nominal availability; actual historical receipt times are unobserved. The replay evaluates a counterfactual alert service under the stated clocks and observation rules.

Paired block resampling holds fitted scores and resulting actions fixed. Unless a table identifies a simultaneous family, intervals are pointwise. The intervals do not include model-fitting uncertainty. Event penalties and implementation costs are appraisal inputs on a common consequence scale; realized organizational costs and benefits are not estimated. A positive opportunity bound identifies possible improvement, while achievement by an available predictor remains an empirical question.

## Opportunity within a fixed event history

Fix a threshold, receipt clock, same-time ordering and deadline. Earlier emissions stand, and each original first event has one suppression decision. Let \(A_T,A_P\) count still-open transient and persistent events. A gate suppresses \(B_T,B_P\), with \(0\le B_T\le A_T\) and \(0\le B_P\le A_P\). Penalties \(c_T,c_P\), gate cost \(C_j\) and the cost \(C_S\) of suppressing every still-open event are nonnegative and share a consequence scale and evaluation period.

The gate's gain over forwarding is

\[
G_j=c_TB_T-c_PB_P-C_j.
\]

Timing-only suppression gains \(G_S=c_TA_T-c_PA_P-C_S\). Thus

\[
G_j-\max(0,G_S)\le\min(c_TA_T,c_PA_P+C_S)-C_j.
\]

**Proof.** \(G_j\le c_TA_T-C_j\). Subtracting the elementary-action envelope and applying \(x-\max(0,x-y)=\min(x,y)\) gives the result. An oracle suppressing every reachable transient event and preserving every persistent event attains equality on this fixed history. Available predictors may fall short of that oracle.

With positive class counts, \(c_P>0\) and free actions, some positive ratio \(r=c_T/c_P\) gives a strict improvement over both elementary actions exactly when

\[
\frac{B_T}{A_T}>\frac{B_P}{A_P}.
\]

For \(0<B_T<A_T\), the improvement interval is

\[
\frac{B_P}{B_T}<r<\frac{A_P-B_P}{A_T-B_T}.
\]

Cross-multiplication gives the stated discrimination condition. If \(B_T=A_T\) and \(B_P<A_P\), sufficiently large positive ratios suffice. A gate suppressing zero transient events cannot strictly beat forwarding; one suppressing every persistent event cannot strictly beat timing-only suppression. If either opportunity class is empty, an elementary action already attains the free oracle outcome. Zero penalties are handled directly in the gain expression.

For \(A_T>0\) and \(c_P>0\), allowing unequal costs gives

\[
\max_{r\ge0}\{G_j-\max(0,G_S)\}
=c_P\left(\frac{B_TA_P}{A_T}-B_P\right)
+\frac{B_T}{A_T}C_S-C_j.
\]

**Proof.** The elementary actions cross at \(r_0=(A_P+C_S/c_P)/A_T\). The difference has slope \(c_PB_T\ge0\) below this point and \(c_P(B_T-A_T)\le0\) above it. Substitution at the crossing establishes the maximum, including flat branches. For \(A_T=0\), the maximum is instead \(-c_PB_P-C_j\).

With free elementary actions and positive class counts, the maximum allowable gate cost is therefore \(c_PA_P(B_T/A_T-B_P/A_P)\). These calculations apply to each fixed action vector. A probability rule whose actions change with the penalty ratio requires its piecewise action curve.

## Withdrawal and service continuation

Let \(N_T,N_P\) count all transient and persistent events and \(E_T(d)=N_T-A_T(d)\) count transient events already emitted by deadline \(d\). Withdrawal before the quarter starts has cost \(C_{\rm off}\ge0\) and gain \(c_TN_T-c_PN_P-C_{\rm off}\) over forwarding. A later gate's gain over the better constant-output action satisfies

\[
Z_j(d)\le\min\{c_TA_T(d),c_PN_P-c_TE_T(d)+C_{\rm off}\}-C_j.
\]

The same reachable-event oracle attains equality for a fixed history. When withdrawal is free, \(c_P>0\), \(E_T(d)>0\) and gate cost is nonnegative, every gate loses to withdrawal for \(c_T/c_P>N_P/E_T(d)\). Equality permits a free oracle tie. A delivery obligation or withdrawal cost changes the available comparison.

A fixed suppression vector's maximum advantage over free forwarding and withdrawal is \(c_P(N_PB_T/N_T-B_P)-C_j\), attained where the elementary actions cross, \(r=N_P/N_T\), for \(N_T>0\). `service_menu.py` also enumerates fitted rules over every interval separated by probability odds \(p/(1-p)\), with exact ties, the zero-ratio forwarding action, probabilities equal to one and one-sided limits handled explicitly. Selected favorable curve regions are descriptive evaluations of saved decisions.

## Earlier deadlines

Against free forwarding and all-open suppression at minutes five and ten, a gate available at \(d\) has ceiling

\[
c_TA_T(d)-\max\{0,c_TA_T(5)-c_PA_P(5),c_TA_T(10)-c_PA_P(10)\}-C_j.
\]

For incomplete calendars, each excluded quarter adds at most one persistent first event, while later reachable events remain a subset of earlier ones. `early_calendar_certificate.py` uses this nesting to bound a late gate against early suppression. These sufficient outer bounds have no claimed attaining completion. In contrast, the joint calendar bounds below include explicit attainment certificates.

The earlier-deadline comparison uses 29,003 complete quarters and evaluates deadline-specific information and training populations together. It identifies differences between configurations rather than a causal effect of moving the clock. The current `specifications/early_deadline.md`, linked to the historical design digest, specifies event eligibility, predictor transformations, learners, chronological fitting windows and the penalty grid. Its 160 fits produce the retained probability and membership files. Paired circular-day intervals use 12,000 common resamples of 304 days, with seven- and fourteen-day blocks. Scores and actions remain fixed during resampling. Full pairwise families, unfavorable comparisons and descriptive concentration checks remain in `extensions/decision_timing/reference_early_deadline/` and `extensions/decision_timing/reference_service_menu/`.

## Coherent calendar completions

For one threshold and timing setting, encode usable prices by their threshold sign. Unknown readings admit either sign; known validated outcomes retain their labels. Each quarter's terminal sign is its successor's incoming state. Conditional on the incoming sign, enumerate feasible terminal signs and first-crossing bins, retaining the first crossing through any later recrossings.

For opportunity shares, a quarter contributes \((l,n)\): a transient first-event indicator \(n\), and an indicator \(l\) that this event remains reachable. To optimize a candidate rational ratio \(a/b\), a two-state dynamic program minimizes or maximizes

\[
\sum(bl-an).
\]

All comparisons use integer arithmetic. The selected feasible counts \((L,N)\) give the next candidate \(L/N\); a zero residual \(bL-aN\) certifies the optimum. Positive denominators in the evaluated settings and the finite feasible state space support exact fractional optimization. Traceback exports uncertain signs and outcomes. A separate replay checks preserved observations, shared boundaries, first events and attained counts.

For service exclusion, the analogous objective is \(N_P-rE_T(d)\), with rational updates for \(N_P/E_T(d)\). Sharpness requires joint attainment of the relevant extrema on the same compatible history. Each reported setting has its own witness; thresholds, clocks and orderings are evaluated separately. The ranges describe the recorded calendar's admissible histories, separately from sampling intervals.

The main completion set preserves finite archived signs. `extensions/calendar_quality/` separately tests missing reception and unresolved threshold signs for readings flagged `DataIssue`. Its 168 settings preserve the distinction between those uncertainty sets. A `DataIssue` flag records uncertainty in publication or calculation; it does not establish that every flagged numeric indication is wrong. The joint sensitivity permits either threshold sign for received, finite DataIssue readings and either sign or non-reception for already missing readings. A lexicographic recurrence maximizes the persistent count and minimizes the early-transient count among those maxima; an unrestricted minimization verifies joint attainment. All 56 pairs equal the quality-sign-only extrema. The [reproduction guide](documentation/reproduce.md#joint-sensitivity) gives the command for this joint sensitivity. `verify_coherent_bounds.py` and the service checks replay exported certificates and compare the dynamic programs with exhaustive short-history enumeration.

## Specifications and fitting populations

The [restricted-gate specification](specifications/restricted_gate_comparison.md) defines the fixed comparison. [Specification lineage](provenance/specification_lineage.csv) records the original and current paths and SHA-256 digests for the archived design records. Historical fit records retain the original digests.

The 160 earlier-deadline fits and 280 minute-ten persistence fits use different eligible training populations. Stored-score evaluation reuses their fitted probabilities. It estimates neither fitting uncertainty nor prospective performance, and the deadline comparison combines changes in information with changes in training populations.

The [reproduction guide](documentation/reproduce.md) covers the calculations, proof checks, witness replays and numerical comparisons. The [result indexes](documentation/results_index.csv) and [supplementary index](documentation/supplementary_results_index.csv) identify their source tables.
