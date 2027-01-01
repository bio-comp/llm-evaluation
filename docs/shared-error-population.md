# Can crossed reference pools isolate shared judge error? (#49)

Two mechanisms give the same crossed covariance **3/64** even when the
true shared departure is zero. A shock shared by human voters gives
known-propensity covariance zero. Coupled judge calls give 3/64 even with
the exact human propensity. This equivalence concerns the crossed moment
alone. It does not imply identical joint observations.

## Reproduce the exact population table

From the repository root in the locked development environment, run

```sh
uv run --frozen python scripts/evaluate_shared_error_population.py \
  fixtures/shared_error_population_v1.json
uv run --frozen python -m pytest tests/test_shared_error_population*.py \
  -q --randomly-seed=490049
```

The command validates the entire `shared-error-population-v1` fixture before
printing one `shared-error-result-v1` JSON report. Invalid input exits 2
with a diagnostic on stderr and no report. The Python entry point is
`llm_evaluation.shared_error_population.evaluate(raw)`, where `raw` is
the UTF-8 design in bytes. No model, random seed or network is needed
for the calculation.

The law is `uniform-q-common-sign-v1`. The pool size is the JSON integer
5. All rationals use reduced strings with positive denominators and no
padding. Write integers as `"0"`, for example, never `"0/1"`. The order of
object members and insignificant whitespace may vary on input. Duplicate
keys and extra fields are invalid. The 16 cells must appear once each in
ascending w, g, s, c order with c changing fastest. The result carries
the parameters, all four quantities and each comparison minus the target.

| Reference bytes | SHA-256 |
| --- | --- |
| Distributed fixture | `cfbf22798235fb474d8205f5883181a411e65bb3a82561b8a969c89873ae6bbe` |
| Locked stdout, UTF-8, two-space indent and final LF | `6b4193bbe0ab2bd88b8bc93659d61b79e974d39e26044b5e53ef61316f4a06a8` |

## What varies

An item has a human yes-vote propensity q uniform on {1/4, 3/4}.
A separate fair sign gives a common departure δ = ±s for both judges,
so p₁ = p₂ = p = q + δ. Each (q, sign) has mass 1/4 even at s = 0.
A and B are the observed vote fractions in two pools of m = 5 voters.
Conditional on the item, human and judge draws are independent.

| Factor | Values | Mechanism |
| --- | --- | --- |
| w | 0, 1/2 | In the absence of a global shock, each pool independently shares one Bernoulli(q) draw with probability w. Otherwise its five draws are independent. |
| g | 0, 1/4 | With probability g one Bernoulli(q) draw supplies all ten votes. Otherwise the two pools are independent given the item. |
| s | 0, 1/8 | Magnitude of the common item departure. |
| c | 0, 1/4 | With probability c both calls J₁ and J₂ share one Bernoulli(p) draw. Otherwise they are independent Bernoulli(p) draws. |

## Reading a row

Use population covariance E[XY] − E[X]E[Y]. All residual means equal
E[δ] = 0 by sign symmetry. Let V = E[q(1−q)] = 3/16 and
U = E[p(1−p)] = V − s². The item departure covariance is S = s².

| Field | Definition | Value |
| --- | --- | --- |
| `target` | Cov(p₁−q, p₂−q) | S |
| `same` | Cov(J₁−A, J₂−A) − E[A(1−A)/(m−1)] | S + [g+(1−g)w]V + cU |
| `cross` | Cov(J₁−A, J₂−B) | S + gV + cU |
| `known` | Cov(J₁−q, J₂−q) | S + cU |

On the independent-vote branch the conditional variance of A and the
expected correction both equal q(1−q)/m. When everyone in A shares a
vote, the correction vanishes while the variance is q(1−q). Crossing
pools removes the within-pool term. Disjoint voters alone cannot guarantee
conditional independence. A global shock contributes gV across pools.
A shared judge draw contributes cU even after both references are
replaced by q. Recovering S by crossing here requires independent pools
and independent judge calls given the item.

For w = s = 0, (g, c) = (1/4, 0) and (0, 1/4) give the example above.
Knowing q separates these two cases in this design. In general paired
outcomes alone need not reveal the latent mechanism. A human yes-vote
probability can be fractional even on an item with a definite binary
answer. Correctness requires a separate key.

The tests independently enumerate all 6 × 6 count pairs and four judge
outcomes in each of four item states. This deterministic diagnostic
measures no real-model accuracy, sampling uncertainty, interval coverage,
causal discovery, deployment readiness or review-policy value. It leaves
the separate known-truth Monte Carlo laboratory and its FINAL design intact.
