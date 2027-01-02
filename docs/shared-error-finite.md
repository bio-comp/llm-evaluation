# Exact finite-task shared-error qualification (#49)

This separate v1 diagnostic extends the [population calculation](shared-error-population.md).
It does not change the original fixture or establish real judge accuracy.

Run the locked command `uv run --frozen python scripts/evaluate_shared_error_finite.py`
for the original 16-cell development law (240 rows). To supply a separate
bounded challenge, pass a JSON file with version `shared-error-finite-v1`,
arm `challenge`, and eight distinct cells with reduced rational string
fields w, g, s, c. The four isolated/joint intermediate nuisance settings
must each appear at both signal levels. Development input has arm
`development` and the immutable PR #82 grid in its original order.
Invalid, duplicate, extra, or oversized input is rejected without a report.
The output is version `shared-error-finite-result-v1` JSON with exact
reduced signed rational strings and stable row order.

Under the known zero residual means, the same-pool score subtracts
A(1-A)/4 from (J1-A)(J2-A), crossed uses (J1-A)(J2-B), and the privileged
known-propensity comparator uses (J1-q)(J2-q). Target S=s² is distinct
from each observed score mean. The score units are integer lattices with
scales 100, 25, and 16. Conditional count distributions are enumerated
exactly; repeated rounds share the item state before mixing. Integer
radix-packed polynomial powers produce exact sums of independent task
contributions; no sampling, simulation seed or floating-point probability
arithmetic is needed.

Fresh: 64 independent one-round items. Copied: 16 independent items with
four identical rows each; repeated: 32 items with two conditionally fresh
rounds. Only fresh and repeated have 640 observed human votes and 128
judge calls when collecting both pools. Copied has 160 and 32. Same-pool
needs only one pool; known q is privileged and not a free practical
reference. Expected Bernoulli draw counts reflect the synthetic shared
events, not independent tasks or real money.

For each estimator and correctly counted panel, calibrate a symmetric
untruncated interval on the two clean signal levels, taking the maximum
of their smallest inclusive 95% radii. Calibrate a separate strict upper
test under clean null at the smallest supported cutoff with upper tail
at most 5%. Reuse fresh thresholds unchanged for the copied/repeated
naive analyses, on their true sampling laws. Thresholds are not retuned
for nuisance or challenge conditions. These are pointwise clean-law
calibrations, not guarantees under reference or call dependence.

Output distinguishes bias, variance, squared-loss risk, target and mean
coverage, false declaration/detection, and two-point interval-set
decisions. Both and neither are distinct abstentions. Conditional error
is null when no singleton is possible. No cost aggregation or power
requirement is implied. The separate two-round switch contrast detects
co-movement but cannot identify its cause or estimate persistent S.
