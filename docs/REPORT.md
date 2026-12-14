# Noise as a Fingerprint: Using Client-Side DP Noise as a Byzantine-Robustness Signal in Federated Learning

*FedShield technical report, v0.1*

---

## Abstract

Cross-silo federated learning (FL) has to meet two requirements at once:
**privacy**, which in practice means client-side DP-SGD with Rényi accounting,
and **robustness** to *Byzantine* participants who send arbitrary updates. The
two are known to conflict. DP noise inflates the variance of honest updates,
and Byzantine-robust aggregators can only tolerate deviations up to that
variance, so attackers have more room to hide (Guerraoui et al., 2021; Allouah
et al., 2023). This report makes three contributions.

1. **A measurement of the conflict.** We measure it end to end in a controlled
   testbed: 10 aggregation rules × 12 attacks, with and without DP, plus four
   ablations, on Fashion-MNIST with non-IID clients.
2. **The Noise-Consistency Filter (NCF).** In DP-SGD the noise in every honest
   update has a scale that is a *public protocol constant*, so the noise
   "fingerprint" of a legitimate update is known exactly. Attacks built from
   averages of honest updates (ALIE, IPM, Min-Max, Min-Sum) average that noise
   away and are left with far too little noise energy. Colluders who submit
   identical vectors sit impossibly close to one another. NCF tests for both:
   - One-sided tests that are *framing-proof*: they depend only on the
     client's own update.
   - A matching-based collusion test that is *never* worse for the honest
     majority: at most one honest update is removed per Byzantine update removed.
3. **An honest evaluation against an adaptive attacker** who knows the defense
   and mimics the DP noise. NCF does not stop this attacker. It falls back
   exactly to the underlying aggregator, and we report this as the main
   limitation.

All numbers in this report are produced by `experiments/analyze.py` from the
raw logs in `results/raw/`.

---

## 1  Problem setting

**Federation.** `n` clients (silos) each hold a private dataset. Every round,
every client starts from the global model `θ`, runs `K` local SGD steps and
returns the model delta `Δ_i`. The server combines the deltas with an
aggregation rule `AGG` and updates `θ ← θ + AGG(Δ_1..Δ_n)`. Data are non-IID,
with label skew drawn from `Dir(α)` (Hsu et al., 2019).

**Privacy.** Each client runs DP-SGD locally (Abadi et al., 2016):

- Poisson sampling at rate `q = B / n_i`.
- Per-example clipping to norm `C`.
- Gaussian noise `N(0, σ²C²I)` added to the clipped sum.
- Normalisation by the fixed expected batch size `B`.

Privacy is tracked per client with an RDP accountant for the sampled Gaussian
mechanism (Mironov et al., 2019) and converted to `(ε, δ)` with Balle et al.
(2020). The guarantee is *sample-level* DP. It holds against the server and
against every other client, whatever aggregation rule is used, because
aggregation is post-processing. `σ` is calibrated so that the *worst-case*
client (the one with the largest `q`) meets the target `ε`, assuming it takes
part in every round. No amplification from client sampling is claimed.

**Threat model.** Up to `f < n/2` clients are Byzantine. They **collude**, they
are **omniscient** (they see every honest update of the current round before
crafting their own), and they know the aggregation rule and all public protocol
constants. This is the strongest threat model in common use.

---

## 2  The noise fingerprint

**Lemma 1 (exact decomposition).** Let `ξ_t ~ N(0, σ²C²I)` be the fresh noise
and `g_t` the clipped gradient sum at local step `t`. An honest DP-SGD update
then satisfies

```
Δ = S + N,      N := -(η/B) Σ_t ξ_t  ~  N(0, s² I_d)   exactly,   s = η √K σ C / B,
                S := -(η/B) Σ_t g_t,   ||S|| ≤ η C Σ_t |B_t| / B  ≤  R := η K C (1 + 5/√B)   w.h.p.
```

*Proof.* The `ξ_t` are i.i.d. and drawn fresh at each step, so their scaled
sum is exactly Gaussian with variance `K η² σ² C² / B²` per coordinate. This
holds even though `g_t` depends on earlier noise through `θ_t`. Each clipped
sum has norm at most `|B_t| C`. The Poisson batch sizes sum to a variable with
mean `≤ KB`, and exceeding `K(B + 5√B)` is a `5√K`-standard-deviation event,
so its probability is negligible (Bernstein). ∎

`s`, `R` and `d` are all **public**: they are protocol constants the server
itself chooses. This is the fingerprint. Every honest update carries an
isotropic Gaussian component with energy `≈ d s²`, and this component is
independent across clients.

**Why common attacks lack the fingerprint (heuristic analysis).** Write
`h = n − f` for the number of honest clients and `μ̂, σ̂` for the
coordinate-wise mean and std of the honest updates. The noise in `μ̂` has
variance `s²/h`, so averaging has removed most of it.

| Attack | Crafted vector | Approximate noise energy | What happens under NCF |
|---|---|---|---|
| ALIE | `μ̂ − z σ̂` (z ≈ 0.39 for n=20, f=4) | `(1/h + z²) d s² ≈ 0.21 d s²` | fails the lower energy test |
| IPM | `−ε μ̂` | `ε² d s² / h ≈ 0` | fails the lower energy test |
| Min-Max / Min-Sum | `μ̂ + γ p`, identical across attackers | ≈ honest energy | distance 0 between colluders, so collusion test |
| Gaussian (λ ≫ 1) | `N(0, λ² σ̄² I)` | `λ² d s²` | fails the upper energy test |

An honest update has energy `||S_i||² + d s²`. In high dimension the
chi-square fluctuation is only `≈ √(2d) s²`, a relative resolution of about
3 % for `d = 50 890`. A noise deficit of tens of percent is therefore detected
with overwhelming probability.

---

## 3  The Noise-Consistency Filter

NCF wraps any inner aggregation rule:
`ncf+<inner>`, e.g. `ncf+cclip`, `ncf+trimmed_mean`.

Let `χ_lo(a) = sqrt(F⁻¹_{χ²_d}(a))` and `χ_hi(a) = sqrt(F⁻¹_{χ²_d}(1 − a))`.
NCF uses `a = α/(2n)` for the per-client tests and `a' = α / C(n,2)` for the
pairwise test.

1. **Upper energy test.** Reject the update if `||Δ_i|| > s χ_hi(a) + R`.
2. **Lower energy test.** Reject the update if `||Δ_i|| < s χ_lo(a) − κR`.
   - `κ = 1` is the *rigorous* variant.
   - `κ = 0` is the *heuristic* variant.
3. **Collusion test.** Build the graph `G` of surviving pairs with
   `||Δ_i − Δ_j|| < √2 s χ_lo(a') − 2κR`. Compute a **uniformly random maximal
   matching** `M` of `G`, and remove both endpoints of every matched edge.
4. **Apply the inner rule** to the survivors with a reduced Byzantine budget
   `f' = max(0, f − #energy-rejected − |M|)`.

Without DP (`s = 0`) NCF is the identity.

**Theorem 1 (validity).** Let `E` be the event that no honest update fails a
test in steps 1–2 and no honest–honest pair forms an edge in step 3. Then:

- In the *rigorous* variant, `P(Eᶜ) ≤ 2α + negl`, with no assumptions.
- In the *heuristic* variant, the same bound holds if `S_i` is independent
  of `N_i`.

*Proof.*

- *Upper test.* `||Δ|| ≤ ||S|| + ||N||` and `||N||/s ~ χ_d`.
- *Rigorous lower test.* `||Δ|| ≥ ||N|| − ||S||`.
- *Heuristic lower test.* Use Anderson's inequality (1955): a centred
  Gaussian gives a symmetric convex set at least as much mass as any
  translate of it, so `P(||S+N|| < r | S) ≤ P(||N|| < r)`.
- *Pairs.* The same arguments apply to `N_i − N_j ~ N(0, 2s²I)`, because noise
  is independent across clients, with slack `2R`.
- *Combining.* Take a union bound over `2n` one-sided tests and `C(n,2)`
  pairs. ∎

The heuristic variant ignores the weak dependence of `S` on earlier noise, so
we check its calibration empirically (Section 5.5).

**Theorem 2 (the collusion step never hurts the honest majority).** On `E`,
every edge of `G` has at least one Byzantine endpoint. A matching is a set of
vertex-disjoint edges, so

```
#honest removed in step 3  ≤  |M|  ≤  #Byzantine removed in step 3 .
```

Consequently:

- If Byzantine clients are a minority, their fraction among the survivors is
  never larger than before filtering.
- The reduced budget `f'` is a valid upper bound on the number of surviving
  Byzantine clients.
- With `f` identical colluders, `2⌊f/2⌋` of them are removed: all of them
  when `f` is even.

*Why a matching and not clustering.* An earlier version of NCF merged
near-duplicates transitively (union-find) and kept one random representative
per cluster. That design has a flaw. A single **bridge** vector
(`μ̂ + noise` with about 0.92 of the honest noise energy) is within the pair
threshold of *every* honest update. It therefore merges the whole federation
into one cluster, which then counts as one vote and destroys the variance
reduction that averaging is supposed to provide. With a matching, a bridge
removes at most one honest update (regression test:
`tests/test_aggregators.py::test_bridge_vector_cannot_collapse_the_federation`).
We report this design iteration because it is a concrete example of the
adaptive attacks a defense of this kind has to anticipate.

**Proposition 3 (no unilateral framing).** Tests 1–2 depend only on the
client's own update. An honest update can be removed only in step 3, and only
together with a matched neighbour that, on `E`, is Byzantine. An attacker who
exactly copies an honest update cannot suppress it: the matched copy and the
original are identical, so the surviving copy keeps the honest vote.

**Detection power and the privacy level.** The rigorous tests have power only
when the noise norm dominates the worst-case signal, i.e. when

```
ρ := s√d / R = σ √(d/K) / (B (1 + 5/√B))  ≫ 1 .
```

**More privacy (larger σ) means a stronger fingerprint.** The heuristic tests
only need `s√d` to be large compared with the chi-square fluctuation, so they
remain powerful even at weak privacy levels.

**What NCF cannot do.** An attacker can add fresh noise `N(0, s²I)` to any
crafted vector (`+mimic` attacks). The result has exactly the honest
fingerprint, and NCF falls back to the inner rule. A second gap is that the
energy budget `≈ d s²` can be spent on a deterministic offset in a chosen
direction. A single such vector is indistinguishable from one noise draw by
any rotation-invariant test. We return to both points in Section 6.
