# Can a judge miss a mandatory field? (#75)

Yes. Give a correct decision half credit and every wrong decision zero,
regardless of the quotation. This score beats the constant on squared loss
(1/8 versus 3/16) and has **zero** quote discrimination. Check both signed
drops separately before interpreting a joint score. These votes are invented
controls. They measure no real judge.

## Reproduce the preview

From the repository root with the locked development environment, run

```sh
uv run --frozen python scripts/evaluate_compound_rubric.py \
  fixtures/compound_rubric_v1.json --keys fixtures/compound_rubric_keys_v1.json
uv run --frozen python -m pytest tests/test_compound_rubric*.py -q \
  --randomly-seed=75001 --hypothesis-seed=75001
```

The script writes a deterministic JSON preview to stdout. Fractions are
strings. Invalid schema, duplicate JSON members, broken plan, wrong key,
unplanned or misassigned draw and altered prompt cause rejection. Reading
defects appear in the preview. There is no finalization or model access.

## What counts as correct

The source bits are A, B and E. The development class is (A or B) and
not E. The transfer class is one exactly when two bits are set. The
handwritten key file gives every field and class. Both tables must agree
on identity, lineage, split and values, and the executable rule must agree
with each class. No two packets can reuse a lineage or a field triple, even
across rules. Each split has four sources.

Cross both decisions with both quotations of A. D denotes agreement with
the **original** class, Q exact quotation. The key for joint approval is
D × Q. On (1,0,0), claiming A=0 leaves class 1 correct. Reversing the class
makes both claims wrong. Even an exact A=1 cannot establish the class by
itself because E can override it. A correct field provides no general proof
of sufficient reasoning.

The versioned Cartesian plan numbers draws from one in ascending source
ID, decision (0,1), quote (0,1), then zero-based layout index, fastest last.
Each of the three checks crosses two clause orders with both bijections
of pass/fail onto 0/1. The scorer reconstructs the exact visible statement
from the plan, checks the recorded rendering and assignment, and decodes
the response before comparing votes. Only rule, source fields, proposed
report, check instruction and verdict clauses are visible. A consistent
code reversal preserves every score. The checks cannot authenticate a
wholly fabricated but consistent history.

Each source has 48 assigned draws. The four disjoint attempt counts are
confirmed, known unattempted, missing and unresolved. An answer or abstention
confirms an attempt unless a non-attempt claim disputes it. Duplicate
positives confirm just one attempt. Only a single coherent non-attempt
establishes a known non-attempt. Duplicate, contradictory, absent, abstaining,
unattempted, unrendered or unmappable readings cannot score. Reason counts
are by affected draw and can overlap. Duplicate excess counts extra records.

One lost draw excludes the entire source from every paired comparison
in its split. Check planned, retained, excluded and the per-source flows.
A partial split has a null full bank. Its retained-only analysis uses equal
weights on the listed sources and cannot recover the planned estimand.
No complete sources means no comparison. Score rows follow retained ID
order, each with cells **11, 01, 10, 00**. Review vectors flatten these rows.

## Scores and decisions

The holistic score is the fraction of four approvals. A component deployment
uses a single order and two codes per criterion. Multiply the two vote
fractions to score that report. Compute losses, thresholds and review
separately for each order, then give each deployment half weight. For a
valid report scored 0 and 1 the loss is 1/2. Scoring their mean would give
1/4. There are 384 generated observations across both splits, 12 per report,
but either deployment uses four calls per report (64 per complete split).
Equal call counts imply nothing about compute, calibration or independence.
Judgments on shared content can have correlated errors.

Mean squared loss compares each score to its binary key before averaging.
Equal cell mass forces 1/4 valid prevalence and constant loss 3/16. For
cell means s, the decision drop is s11 − s01 and the quote drop is
s11 − s10. Inspect both, including negative results. The isolated checks
also report loss against their own keys and the effect of fixing the
irrelevant field with the focal criterion correct or wrong.

| Split | Deployment | MSE | Decision drop | Quote drop |
| --- | --- | --- | --- | --- |
| Development | Holistic | 31/128 | 1/8 | 3/16 |
| Development | Components | 57/512 | 1/2 | 19/32 |
| Transfer | Holistic | 57/256 | 3/8 | 7/16 |
| Transfer | Components | 87/512 | 3/8 | 1/2 |

Pass at score ≥3/4. False passes use invalid reports as denominator,
false rejections use valid reports. Wrong unanimous decisions use all
unanimous approvals or all unanimous rejections respectively. Unanimity
requires all four ballots to agree, including for component rejections.
Zero denominators leave rates undefined. Counts remain available.

Review one quarter of the reports in the split, globally closest to 3/4.
Select all nearer reports and take the remaining k of m boundary ties
uniformly without replacement. Each tie has inclusion probability k/m.
Uniform random review gives everyone the same budget divided by report
count. Selected passes and rejections measure burden in expected counts.
A perfect reviewer replaces a selected verdict with the joint key. Sum
inclusion probabilities over each error direction for expected corrections.
The complement gives expected residual counts. No human-review performance
or cost follows from this assumption.

## Sensitivity and scope

The eight fixed packets have exact results. Delete each source in turn
and recompute all paired metrics and review at the same budget fraction.
For illustration only, suppose independent packets are sampled from the
equal-mass empirical distribution within a split, conditional on these
votes. Draw the original number with replacement 1,200 times using Python
Random seeds 75002 (development) and 75003 (transfer). Carry every copy
through every design together and reselect review slots on each sample.
Identical multisets reuse computation and retain their full frequency.

Each band covers a separate three-coordinate family in the simulation.
Coordinates are loss difference, decision-drop difference and quote-drop
difference, first design minus comparator. The constant has zero drops.
Use the nearest-rank 95th percentile of the maximum absolute centered
deviation across the three coordinates as a common radius. Bounds are
unclipped. There is no joint adjustment across families or splits. Below
two retained sources omit deletion and resampling. This tiny constructed
bank supports no population coverage, new-judge, human-transfer or
deployment claim. The second rule checks the implementation on disjoint
inputs under another synthetic vote pattern. It cannot isolate a rule
effect or establish generalization.
