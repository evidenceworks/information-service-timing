# Comparison among existing alert gates

Scientific specification for the archived exploratory analysis.
This record is not a new preregistration. The original
document digest and the current specification digest are recorded in
`provenance/specification_lineage.csv`.

The forwarding comparison tests whether a given gate improves on forwarding. This extension distinguishes that condition from having the largest net gain among the eight evaluated actions. It evaluates the saved gate decisions without refitting, changing thresholds or observing later outcomes.

For each of the seven threshold settings, two nominal clocks, two same-minute orderings and two numerical variants, use the original counts of suppressed transient and persistent events. For positive persistent-event penalty, write r = c_T / c_P. At zero incremental cost the gain in persistent-penalty units is B_T r - B_P. Enumerate the exact rational intersections of these eight lines and identify their upper envelope for every r >= 0. Preserve all ties. The word best refers only to the recorded losses of these fixed evaluated actions, with the stated valuations.

Report the full set of scenarios, including adverse or tied alternatives. For nonzero and unequal incremental costs, compare B_T c_T - B_P c_P - Delta C directly. A gain above zero establishes improvement over forwarding; comparison with every other evaluated gate establishes the preferred recorded action. These are different conditions.

Also decompose prevented transient events into the share still open and the fraction of that open set suppressed. Count persistent suppression separately. The decomposition describes the same observations, without an additional significance test or a claim about performance of an earlier classifier.

The computation is exploratory and conditional on the original fitted scores and recorded events. It neither estimates actual financial value nor selects a new prospectively validated policy. All outcomes end in October 2026. The original prospective protocol remains unchanged.
