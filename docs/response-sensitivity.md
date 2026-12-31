# Offline binary response sensitivity (#73)

This is a finite, synthetic diagnostic, not an estimate of a model's ability,
latent measurement invariance, causal mechanism, or performance on new items.
No inference service is used. Input and result contracts are versioned independently.

## Reproduce

From the project root with the locked development environment:

```sh
uv run --locked python scripts/evaluate_response_sensitivity.py fixtures/response_sensitivity_v1.json
uv run --locked python scripts/evaluate_response_sensitivity.py fixtures/response_sensitivity_v1.json --keys fixtures/response_sensitivity_keys_v1.json
uv run --locked pytest tests/test_response_sensitivity*.py -q --randomly-seed=73002
```

The report is JSON; exact rational numbers are serialized as strings (including
negative values). The key-free path never consumes an answer key. Optional keys
are independently checked against the integer criterion; invalid keys raise
rather than changing the key-free answer. A rejected structural input raises
a validation error; structurally valid but incomplete or contradictory
observations return explicit reasons and unavailable estimates.

## Design and membership

The fixture contains two distinct artificial sources: alpha (A=9, B=4) and
beta (A=2, B=7). There are two fixed policy strata and two draws in each of eight
cells per source, plus two separate reversed-criterion draws per source.
The three-bit cell is O (displayed order), L (label map), V (instruction version).
The independent plan specifies every source, cell, replicate, draw identity,
seed and execution order. Run order—not row/file order—records the schedule.
The fixture has a fixed reset context; its two deterministic policies always
choose the displayed first (alpha) or printed zero (beta). Distinct planned
seeds 730100–730135 and a shuffled schedule (seed 73001) are fixed before
responses; these degenerate policies do not consume the random seeds. This
is a known synthetic law, not evidence that different seeds prove independence.
The exact nondegenerate independent and dependent laws are separate tests.

The rendering table (both instructions) is:

| O | L | First | Second | Printed 0 selects |
|---|---|---|---|---|
| 0 | 0 | A:0 | B:1 | A |
| 0 | 1 | A:1 | B:0 | B |
| 1 | 0 | B:1 | A:0 | A |
| 1 | 1 | B:0 | A:1 | B |

Here A/B identify semantic options, not printed codes. Actual displayed lines
and instruction are checked against the plan, including the distinct integer
values. Both paraphrases ask for the larger integer; the separate reversal
asks for the smaller integer at the reference layout. The schema permits
consistent token renaming and equivalent semantic identity changes, not an
arbitrary natural-language equivalence claim.

The observed records must join exactly once to planned draws; alternate row
identifiers do not legitimize duplicate assignments, draw reuse or mismatched
seed/order/context. Sources cannot repeat the same declared lineage or unordered
integer pair. A wholly fabricated replacement plan and coherent history cannot
be disproved by identifiers alone: preserve the independently frozen plan and
authentic acquisition records when applying the contract. There is no external
provenance authentication in this offline fixture.

Cube and reversal flows separately count planned assignments, matched records,
attempted assignments, known non-attempts, missing records, duplicate excess,
usable assignments, and complete eligible sources; extra unmatched records
are counted separately. Reasons may overlap. Source usability requires all
the section's draws; reversal eligibility also requires the reference cell.
Eligibility for the adjusted statistic additionally requires a declared stable
independent design, reset and unique planned seeds. Complete sources may have
individual output even when the bank is blocked. Invalid/missing cube records
or any unexpected assignment block the planned balanced cube bank: no selective
source deletion. Reversal-only loss is reported separately and does not enter
the cube. Unverified relations have descriptive raw rates only; predeclared
unverified sources do not become invariant comparisons. Missing or corrupt
mappings are never scored. A reason or null is not zero.

## Estimands and exact controls

For equal samples of r≥2 with B counts x,y, compare all r² cross pairs. D =
[x(r−y)+y(r−x)]/r²; W = [x(r−x)+y(r−y)]/[r(r−1)]. These are all-pairs
switch rate and the average of the two distinct unordered within-cell
disagreement rates. Signed excess is D−W; do not clip it. Keep directional
cross counts and y/r−x/r separate. Orient edges from level zero to one, holding
the other two factors fixed. Average four edges within each source-axis,
then weight planned invariant sources equally (also report fixed family strata).
There are 12 cube edges per source; pairs are not independent item observations.

Under stable independent Bernoulli draws on both sides, E[D−W]=(p−q)².
The finite realized difference can be negative. Shared draws, unstable sampling,
unknown dependence, or carryover make that interpretation unavailable;
preserve raw D and W. A known time-schedule counterexample shows apparent
wording sensitivity without a wording effect; this does not provide a sequential
invariance test. A caller's truthful design declaration matters, and a coherent
false declaration is not mechanically detectable from IDs.

For independently verified invariant unique binary truth and equal endpoint
weights, average endpoint error = D/2 + both-wrong cross-pair rate. D/2 is
a logical lower bound even under dependent draws. It is not a bound on either
endpoint, an adjusted score, or a reversed/unverified criterion. Optional
keyed scoring reports endpoint accuracy, both-wrong rate, correct/wrong
transitions and cross-pair counts. A perfect and an inverted solver both flip
on required-change comparisons: correctness is indispensable. Cross pairs do
not identify an individual counterfactual response on the same draw.

The fixed fixture has bank O/L D=1/2, W=0, excess=1/2; V all zero.
Cube accuracy is 1/2. Literal pair enumeration and an independent count
calculation check all 336 ordered binary tables for r=2,3,4, both common-key
identities, exact independent laws, and copy/complement coupling. Policy
controls distinguish slot, code, wording, stable error, opposite shifts,
selection and time; Hypothesis tests shuffle and consistent recoding.
The fixed-bank values are exact arithmetic, not a sampling interval.
New draws on these sources and new sources from a defined population are
different uncertainty questions; no population, calibration, causal parent,
production threshold, prompt recommendation, paired-sampling estimator or
three-category extension is supplied.

A known non-attempt may have no rendered content; an answered observation
must carry the actual rendering. Attempt status is classified per assigned
draw: a positive attempt claim with no contradictory non-attempt claim
counts as attempted, even if duplicate records make the draw unusable for
scoring. A mixture of positive and non-attempt claims is unresolved, not
confirmed attempted or certified non-attempted. A source counts as attempted
only if it has at least one confirmed attempted draw in that section.
Endpoint B counts are reported
alongside cross-pair counts, so stable all-A and stable all-B evidence is not
collapsed into the same observed response distribution.
