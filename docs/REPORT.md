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
   `||Δ_i − Δ_j|| < √2 s χ_lo(a') − 2κR`. Compute a **maximal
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

---

## 4  Experimental setup

| | |
|---|---|
| Data | Fashion-MNIST (60k train / 10k test), standardised |
| Federation | 20 silos, full participation, Dirichlet label skew `Dir(0.5)` |
| Model | MLP 784–64–10 (d = 50 890 parameters), ReLU |
| Local training | K = 10 SGD steps per round, η = 0.1, expected batch B = 64, 100 rounds |
| Privacy | client-side DP-SGD, C = 1, σ calibrated per run for the worst-case client: ε = 2 at δ = 1e-5 (σ ≈ 3.6–6.7, depending on the seed's partition) |
| Byzantine | f = 4 of 20 (20 %), omniscient and colluding |
| NCF | α = 1e-3, heuristic lower test unless stated |
| Seeds | 3 per configuration in the main grids, 1–2 in the ablations |

Accuracies are final test accuracies after 100 rounds, reported as mean ± std
over seeds. "Worst case" is the minimum over attacks. † marks an adaptive
(noise-mimicking) attack. All 896 runs were executed on a single laptop CPU, four at a time
(median ≈ 107 s per run, ≈ 34 CPU-hours in total).

## 5  Results

### 5.1  RQ1: the privacy–robustness tension is severe

**Without DP, every robust rule handles every attack.** Worst-case accuracy is
80–83 % for all rules except Krum and Bulyan, and ALIE barely registers
(84.8 % vs 85.1 % clean). Full table: `results/tables/main_nodp.md`.

**With client-side DP at ε = 2, the same attacks become devastating.**
Worst-case accuracy of the baselines drops to 5–36 %. FLTrust is the
exception at 69 %, but it relies on a *trusted root dataset* on the server.
Three observations:

* **DP turns a "little" attack into a large one.** ALIE moves each coordinate
  by `z·σ̂`. Under DP, `σ̂` is dominated by the privacy noise, so the attacker's
  permitted shift grows with it: ALIE goes from −0.3 points without DP to
  −23 points with DP against FedAvg.
* **Coordinate-wise robust statistics do worse than plain averaging.**
  Median and trimmed mean reach 30–42 % under ALIE, versus 54 % for the mean.
  The attackers' identical values sit exactly where the order statistics are
  taken.
* **Selection- and geometry-based rules collapse.** Krum (5 % under IPM) and
  the geometric median (12 % under IPM) are captured by the tight cluster of
  colluding vectors. Honest DP updates are spread out by noise, so they never
  form such a cluster. Krum also forgoes noise averaging, so it is poor even
  without an attack (62 %).

### 5.2  RQ2: the noise fingerprint neutralises non-adaptive attacks

Final test accuracy (%) under client-side DP at ε = 2, mean ± std over 3 seeds (`results/tables/main_dp.md`):

| Aggregator | No attack | Sign flip | Gaussian | Label flip | ALIE | IPM | Min-Max | Min-Sum | Worst case |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FedAvg (mean) | **77.0 ± 0.5** | 72.7 ± 0.9 | 60.8 ± 5.0 | 74.6 ± 0.7 | 53.8 ± 7.3 | 76.1 ± 0.4 | 35.8 ± 5.7 | 36.7 ± 6.0 | 35.8 |
| Coord. median | 76.5 ± 0.6 | 72.2 ± 0.6 | 75.3 ± 0.4 | 73.5 ± 0.9 | 30.5 ± 4.6 | 72.5 ± 0.7 | 28.7 ± 3.8 | 28.6 ± 4.7 | 28.6 |
| Trimmed mean | 76.8 ± 0.5 | 72.5 ± 1.0 | 75.7 ± 0.6 | 74.4 ± 0.7 | 42.3 ± 7.0 | 75.5 ± 0.3 | 29.0 ± 4.5 | 29.8 ± 4.0 | 29.0 |
| Krum | 61.8 ± 5.9 | 52.0 ± 4.5 | 60.4 ± 5.3 | 53.2 ± 10.3 | 28.2 ± 4.5 | 5.1 ± 4.1 | 15.8 ± 3.1 | 18.9 ± 8.0 | 5.1 |
| Multi-Krum | 76.7 ± 0.6 | 72.2 ± 1.0 | 76.5 ± 0.5 | 74.1 ± 1.0 | 47.6 ± 9.7 | 75.4 ± 0.6 | 30.7 ± 4.7 | 31.2 ± 5.1 | 30.7 |
| Bulyan | 74.4 ± 1.8 | 69.1 ± 2.8 | 74.8 ± 1.0 | 71.0 ± 2.0 | 27.5 ± 5.2 | 33.5 ± 8.8 | 26.8 ± 5.6 | 20.9 ± 0.7 | 20.9 |
| Geo. median (RFA) | 77.0 ± 0.4 | 72.7 ± 0.9 | 76.1 ± 0.7 | 74.6 ± 0.7 | 33.3 ± 4.4 | 11.9 ± 6.4 | 33.4 ± 4.2 | 33.2 ± 4.6 | 11.9 |
| Centered clip | **77.0 ± 0.5** | 72.7 ± 0.9 | 76.1 ± 0.8 | 74.6 ± 0.7 | 53.8 ± 7.4 | 76.1 ± 0.4 | 36.0 ± 6.1 | 36.5 ± 5.9 | 36.0 |
| FLTrust | 70.6 ± 3.0 | 69.9 ± 2.8 | 70.1 ± 3.1 | 70.3 ± 3.0 | 69.7 ± 2.7 | 70.0 ± 2.7 | 69.4 ± 3.1 | 69.6 ± 2.5 | 69.4 |
| Bucketing + CClip | 77.0 ± 0.4 | **72.7 ± 0.9** | 75.3 ± 1.0 | **74.6 ± 0.7** | 53.8 ± 7.5 | 76.1 ± 0.4 | 36.4 ± 5.3 | 37.3 ± 5.7 | 36.4 |
| NCF + mean | **77.0 ± 0.5** | 72.7 ± 0.9 | 76.5 ± 0.5 | 74.6 ± 0.7 | 76.5 ± 0.5 | 76.5 ± 0.5 | 76.5 ± 0.5 | 76.5 ± 0.5 | 72.7 |
| NCF + median | 76.5 ± 0.6 | 72.2 ± 0.6 | 75.9 ± 0.4 | 73.5 ± 0.9 | 75.9 ± 0.4 | 75.9 ± 0.4 | 75.9 ± 0.4 | 75.9 ± 0.4 | 72.2 |
| NCF + trimmed mean | 76.8 ± 0.5 | 72.5 ± 1.0 | 76.5 ± 0.5 | 74.4 ± 0.7 | 76.5 ± 0.5 | 76.5 ± 0.5 | 76.4 ± 0.3 | 76.4 ± 0.3 | 72.5 |
| NCF + CClip | **77.0 ± 0.5** | 72.7 ± 0.9 | **76.5 ± 0.5** | 74.6 ± 0.7 | **76.5 ± 0.5** | **76.5 ± 0.5** | **76.5 ± 0.5** | **76.5 ± 0.5** | 72.7 |
| NCF + Multi-Krum | 76.7 ± 0.6 | 72.2 ± 1.0 | 76.5 ± 0.5 | 74.1 ± 1.0 | 76.5 ± 0.5 | 76.5 ± 0.5 | 76.2 ± 0.4 | 76.2 ± 0.4 | 72.2 |

NCF restores near-clean accuracy against every non-adaptive attack. Sign flip
and label flip still pass the energy test: they are generated honestly with
real DP noise, so they carry the fingerprint. They are then handled by the
inner rule, and they are weak attacks to begin with.

**Detection.** Per-round counts of surviving Byzantine updates and honest
false rejections, by privacy level and lower-test variant
(`results/tables/detection_eps.md`):

| Lower test | ε | ALIE: surviving (of 4) | IPM: surviving | Min-Max: surviving | Honest false rejections (all runs) |
|---|---:|---:|---:|---:|---:|
| heuristic | 1 | 0.00 | 0.00 | 0.00 | 0.062% |
| heuristic | 2 | 0.00 | 0.00 | 0.00 | 0.000% |
| heuristic | 8 | 0.00 | 0.00 | 0.00 | 0.000% |
| rigorous | 1 | 0.00 | 0.00 | 0.00 | 0.000% |
| rigorous | 2 | 0.00 | 0.00 | 0.00 | 0.000% |
| rigorous | 8 | 0.00 | 0.00 | 0.00 | 0.000% |

**Calibration.** On honest-only federations (`ablation_fpr`), the empirical
false-rejection rate stays within the per-client bound `3α/n` (energy test
`α/n` plus collusion test `2α/n`). An instrumented run at ε = 2 with α = 0.2
gives:

- **lower energy test:** 13 rejections out of 2 000 checks, against ≈10
  expected;
- **pair test:** 16 honest–honest edges out of 19 000 pairs, against ≈20
  expected;
- **standardised energy:** `(‖Δ‖²/s² − d)/√(2d)` has mean 0.01.

The heuristic test is therefore well calibrated in practice: the weak
dependence between `S` and `N` that Theorem 1 sets aside has no measurable
effect at this scale.

![FPR calibration](../results/figures/fpr.png)

### 5.3  RQ3: adaptive attackers

The same grid against noise-mimicking (†) attackers, which add a fresh `N(0, s²I)` draw to their crafted vector (`results/tables/adaptive_dp.md`):

| Aggregator | No attack | ALIE† | IPM† | Min-Max† | Min-Sum† | Worst case |
|---|---:|---:|---:|---:|---:|---:|
| FedAvg (mean) | **77.0 ± 0.5** | 54.1 ± 7.5 | 75.7 ± 0.6 | 37.0 ± 5.9 | 38.4 ± 5.4 | 37.0 |
| Coord. median | 76.5 ± 0.6 | 50.9 ± 9.6 | 75.3 ± 0.3 | 31.2 ± 9.9 | 32.0 ± 10.3 | 31.2 |
| Trimmed mean | 76.8 ± 0.5 | 52.2 ± 8.7 | 75.7 ± 0.5 | 35.0 ± 6.6 | 35.7 ± 6.8 | 35.0 |
| Krum | 61.8 ± 5.9 | 60.4 ± 5.3 | 60.2 ± 5.6 | 60.4 ± 5.3 | 60.4 ± 5.3 | 60.2 |
| Multi-Krum | 76.7 ± 0.6 | **76.5 ± 0.5** | 75.6 ± 0.5 | 76.5 ± 0.5 | 76.5 ± 0.5 | 75.6 |
| Bulyan | 74.4 ± 1.8 | 65.5 ± 5.5 | 73.7 ± 1.3 | 50.2 ± 9.7 | 51.0 ± 8.7 | 50.2 |
| Geo. median (RFA) | 77.0 ± 0.4 | 55.1 ± 8.2 | **75.8 ± 0.6** | 40.4 ± 5.5 | 40.7 ± 5.8 | 40.4 |
| Centered clip | **77.0 ± 0.5** | 55.1 ± 8.3 | 75.7 ± 0.6 | 40.4 ± 5.5 | 40.6 ± 5.7 | 40.4 |
| FLTrust | 70.6 ± 3.0 | 70.0 ± 2.8 | 70.1 ± 3.0 | 69.7 ± 2.6 | 69.7 ± 2.7 | 69.7 |
| Bucketing + CClip | 77.0 ± 0.4 | 54.9 ± 8.2 | **75.8 ± 0.6** | 38.5 ± 5.4 | 39.3 ± 5.5 | 38.5 |
| NCF + mean | **77.0 ± 0.5** | 54.1 ± 7.5 | 75.7 ± 0.6 | 76.5 ± 0.5 | 76.5 ± 0.5 | 54.1 |
| NCF + median | 76.5 ± 0.6 | 50.9 ± 9.6 | 75.3 ± 0.3 | 75.9 ± 0.4 | 75.9 ± 0.4 | 50.9 |
| NCF + trimmed mean | 76.8 ± 0.5 | 52.2 ± 8.7 | 75.7 ± 0.5 | 76.5 ± 0.5 | 76.5 ± 0.5 | 52.2 |
| NCF + CClip | **77.0 ± 0.5** | 55.1 ± 8.3 | 75.7 ± 0.6 | **76.5 ± 0.5** | **76.5 ± 0.5** | 55.1 |
| NCF + Multi-Krum | 76.7 ± 0.6 | **76.5 ± 0.5** | 75.6 ± 0.5 | 76.5 ± 0.5 | 76.5 ± 0.5 | 75.6 |

Noise mimicry restores the fingerprint, but only ALIE† and IPM† get through.
**Min-Max† and Min-Sum† are still removed in every round.** Their optimiser
pushes the crafted offset to the edge of the honest spread, so the offset is
already about as large as a full noise draw. Adding a second, independent draw
on top gives a norm of about `1.45 s√d` (measured in a synthetic check), far
above the upper energy bound.

ALIE† and IPM† have small offsets and pass. For them NCF reduces exactly to
its inner rule, so a mimicking ALIE costs NCF + CClip as much as it costs
plain CClip (55.1 %). This is the expected and documented limitation.

The table also shows something we did not anticipate. **Mimicry makes the
attackers easier to spot by distance.** A mimicking update carries its
adversarial offset *on top of* a full noise draw, so it lies slightly farther
from the honest updates than they lie from each other. Multi-Krum exploits
exactly this. Composing the two rules, **NCF + Multi-Krum**, covers both
regimes: NCF removes the noise-deficient and colluding vectors, and Multi-Krum
removes the noise-mimicking ones.

An attacker who knows both defences could spend less of the noise budget on
its offset in order to stay inside Multi-Krum's selection. Characterising that
trade-off is left to future work.

### 5.4  Ablations

**Privacy level.** We swept ε ∈ {1, 2, 8} with ALIE, Min-Max, IPM and no
attack.

- **Baselines.** More privacy makes the baselines *more* vulnerable. ALIE
  against CClip gives 38 % at ε = 1, 54 % at ε = 2 and 73 % at ε = 8.
- **NCF + CClip.** Under every attack it stays within 1.6 points of the
  clean accuracy: 72.6 vs 74.2 % at ε = 1, 76.5 vs 77.0 % at ε = 2 and
  78.4 vs 78.6 % at ε = 8. The small gap is the price of averaging 16
  instead of 20 noisy updates once the attackers are removed.

The tension and the fingerprint are two faces of the same quantity, the
noise scale `s`.

![epsilon](../results/figures/epsilon.png)

**Heterogeneity** (Dir α ∈ {0.1, 0.5, 100}, ε = 2):

- *α = 0.1:* NCF + CClip gets 52.5 % under both ALIE and Min-Max, against
  20–29 % for the baselines.
- *α = 100 (near-IID):* NCF gets 78.5 %, against 52–73 % for the baselines.

The extremely non-IID regime is hard for every method; a clean reference at
α = 0.1 was not part of the trimmed ablation.

**Byzantine fraction** (f ∈ {2, 4, 8} of 20, ε = 2):

- *f = 2:* two Min-Max attackers already pull FedAvg and CClip down to 38 %.
- *f = 8 (40 % Byzantine):* NCF + CClip keeps 74.1 %, while FedAvg falls to
  22 %, CClip to 19–20 % and trimmed mean to 11 %.

![byzfrac](../results/figures/byzfrac.png)

---

## 6  Limitations and threats to validity

* **Adaptive mimicry.** NCF only raises the bar; an attacker who reproduces
  the noise process falls back to the inner rule. Section 5.3 suggests that
  distance-based selection partially closes this gap, but we have not proven
  that.
* **The energy budget can carry a deterministic offset.** A surviving
  Min-Max-style vector of norm ≈ `s√d` aimed in one direction cannot be told
  apart from a single Gaussian draw by any rotation-invariant test.
  Persistent attackers must push in a consistent direction across rounds,
  whereas honest noise is independent across rounds, so *temporal*
  consistency tests are the natural next step.
* **Scope.** We use a single dataset, a small MLP, 20 silos with full
  participation, and sample-level DP. User-level DP (DP-FedAvg), client
  subsampling, and larger models (CNNs, transformers, where d is far larger
  and the chi-square concentration even sharper) remain to be tested.
* **Implementation fidelity.** The training loop is plain NumPy (float64). The
  privacy accountant is checked against numerical integration and the exact
  Gaussian mechanism, but it has not been audited against an external library
  in this environment.

## 7  Related work

**Federated learning and DP.**
- FedAvg (McMahan et al., 2017).
- DP-SGD (Abadi et al., 2016).
- RDP accounting (Mironov, 2017; Mironov et al., 2019).
- Improved conversion (Balle et al., 2020).

**Byzantine-robust aggregation.**
- Krum (Blanchard et al., 2017).
- Coordinate-wise median and trimmed mean (Yin et al., 2018).
- Bulyan (El Mhamdi et al., 2018).
- RFA (Pillutla et al., 2022).
- Centered clipping (Karimireddy et al., 2021).
- Bucketing (Karimireddy et al., 2022).
- FLTrust (Cao et al., 2021).

**Attacks.**
- ALIE (Baruch et al., 2019).
- IPM (Xie et al., 2020).
- Min-Max and Min-Sum (Shejwalkar & Houmansadr, 2021).

**Robustness under privacy.** Guerraoui et al. (2021) show that DP and
Byzantine resilience do not simply compose. Allouah et al. (2023) formalise
the privacy–robustness–utility trilemma.

**Similarity-based sybil detection.** FoolsGold (Fung et al., 2020) flags
clients whose updates are suspiciously similar; our collusion test is related
in spirit. Here, however, the honest spread is a *known* quantity, which
gives calibrated thresholds and the matching guarantee.

We are not aware of prior work that uses the public scale of client-side DP
noise as a detection statistic. The idea is simple, though, and may exist
elsewhere in another form, so we make no priority claim beyond this
implementation and analysis.

## 8  Reproducibility

```bash
python -m pip install -e ".[dev]"
pytest -q                                  # ~90 tests, offline
bash experiments/run_all.sh 8              # all sweeps → results/raw/*.jsonl (resumable)
python experiments/analyze.py              # tables, figures, summary.json
```

Every configuration is keyed by a hash of its full config. Runs are
deterministic given the seed: an independent re-run of a configuration
reproduces its learning curve bit for bit.
