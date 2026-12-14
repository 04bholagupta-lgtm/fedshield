<div align="center">

# FedShield

**Byzantine-robust, differentially private federated learning with a defense that treats DP noise as a fingerprint**

[![CI](https://github.com/04bholagupta-lgtm/fedshield/actions/workflows/ci.yml/badge.svg)](https://github.com/04bholagupta-lgtm/fedshield/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![Dependencies](https://img.shields.io/badge/deps-numpy%20%2B%20scipy-informational)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

## The problem

Hospitals, banks and phone makers want to **train one model on data that cannot leave their premises**.
Federated learning (FL) addresses this, but a real deployment has to meet two requirements at the same time:

* **Privacy.** Model updates leak training data (membership inference, gradient inversion). The standard fix is
  **DP-SGD**: clip each example's gradient and add Gaussian noise. The privacy cost is tracked as `(ε, δ)`.
* **Robustness.** Some participants may be compromised or malicious (**Byzantine**). They can send carefully
  crafted updates that quietly wreck the model. Defenses replace the plain average with a robust statistic
  (median, trimmed mean, Krum, …).

**These two defenses interfere with each other.** Robust aggregators can only bound how far an update is allowed
to deviate from the others. DP noise makes honest updates deviate a lot, so attackers get much more room to hide.
FedShield is a research testbed for measuring this conflict, and it contributes a defense built on one observation:

> **In DP-SGD the noise scale is a public protocol constant.** Every honest update therefore carries Gaussian noise
> whose energy the server knows exactly: a *fingerprint*. Stealthy attacks are built from **averages** of honest
> updates, which **average the noise away**, and colluders who send identical vectors are **impossibly close** to one
> another. Both can be tested for.

## Contributions

1. **A unified, tested FL testbed in pure NumPy:**
   * client-side **DP-SGD** with Poisson sampling and per-example clipping, using the ghost-norm trick (no per-example
     gradients are materialised);
   * an exact **Rényi-DP accountant** for the sampled Gaussian mechanism;
   * **10 aggregation rules** and **8 attacks, plus adaptive variants**;
   * Dirichlet non-IID partitioning and a resumable parallel sweep engine.
2. **An empirical study of the privacy-robustness tension.** 896 federated training runs on Fashion-MNIST,
   including ablations over ε, data heterogeneity, Byzantine fraction and test calibration.
3. **The Noise-Consistency Filter (NCF).** A drop-in wrapper for any aggregation rule (`ncf+<rule>`):
   * **energy tests** that check whether ‖Δ‖ is consistent with the public DP noise scale. They are rigorous, or
     follow from Anderson's inequality, and they are *framing-proof* because each one looks only at the client's own
     update;
   * a **matching-based collusion test** with a provable guarantee: it removes at most one honest update per
     Byzantine update removed, so it can never shift the balance toward the attackers.
4. **An honest adaptive evaluation.** An attacker who knows the defense and mimics the noise (`+mimic`) can evade
   NCF, and NCF then degrades exactly to the underlying rule. We also red-teamed an earlier NCF design: a single "bridge"
   vector could collapse the whole federation into one vote. The fix is documented in the
   [technical report](docs/REPORT.md).

## Results

All numbers come from **896 federated training runs**: Fashion-MNIST, 20 silos, 4 of them Byzantine, `Dir(0.5)` label
skew, 100 rounds, an MLP with 50,890 parameters. Every table and figure is regenerated from the raw logs by
[`experiments/analyze.py`](experiments/analyze.py).

**Client-side DP-SGD at ε = 2 (δ = 1e-5).** Final test accuracy (%), mean over 3 seeds. † marks an adaptive attacker
that adds a fresh DP-scale noise draw to its crafted update.

| Aggregator (DP, ε = 2) | No attack | ALIE | IPM | Min-Max | Min-Sum | Worst case (7 attacks) | Worst case incl. adaptive† |
|---|---:|---:|---:|---:|---:|---:|---:|
| FedAvg (mean) | 77.0 | 53.8 | 76.1 | 35.8 | 36.7 | 35.8 | 35.8 |
| Trimmed mean | 76.8 | 42.3 | 75.5 | 29.0 | 29.8 | 29.0 | 29.0 |
| Centered clip | 77.0 | 53.8 | 76.1 | 36.0 | 36.5 | 36.0 | 36.0 |
| Multi-Krum | 76.7 | 47.6 | 75.4 | 30.7 | 31.2 | 30.7 | 30.7 |
| FLTrust | 70.6 | 69.7 | 70.0 | 69.4 | 69.6 | 69.4 | 69.4 |
| **NCF + CClip** (ours) | 77.0 | 76.5 | 76.5 | 76.5 | 76.5 | 72.7 | 55.1 |
| **NCF + Multi-Krum** (ours) | 76.7 | 76.5 | 76.5 | 76.2 | 76.2 | 72.2 | 72.2 |

Clean FedAvg reaches 77.0 % under DP and 85.1 % without it. FLTrust is the only baseline that holds up, but it needs
a trusted, labelled dataset on the server; NCF does not.

![Privacy-robustness tension](results/figures/tension.png)

**What the numbers show**

* **DP breaks robust aggregation.** Without DP, every robust rule except Krum and Bulyan keeps 80–83 % worst-case
  accuracy. At ε = 2 the same rules fall to 5–36 %. ALIE costs FedAvg 0.3 points without DP and 23 points with it:
  the attacker's allowed deviation grows with the privacy noise.
* **NCF removes every non-adaptive stealth attacker.** Under ALIE, IPM, Min-Max and Min-Sum at ε = 2, on average
  0.00 of the 4 Byzantine updates survive the filter per round, with no honest update rejected. ALIE, IPM and
  Min-Max give the same result at ε = 1 and 8 (honest false rejections: 0.06 % at ε = 1, 0 at ε = 8). Accuracy under these attacks is 76.2–76.5 %, against 77.0 % with no attack.
* **NCF's worst case is sign flip (72.2–72.7 %).** A sign-flipped update carries genuine DP noise, so it passes the
  energy test by design. It is a weak attack: it costs plain FedAvg the same 4 points.
* **Noise mimicry lets ALIE and IPM through, as expected.** (Min-Max† and Min-Sum† overshoot the upper energy bound
  and are still removed.) ALIE† takes NCF + CClip to 55.1 %, exactly what it costs plain CClip.
  But a mimicking update sits *farther* from the honest updates than they sit from each other, and Multi-Krum catches
  it. **NCF + Multi-Krum keeps at least 75.6 % under every adaptive attack and 72.2 % in the worst case overall.**
* **The effect holds across settings.** At ε = 1, NCF + CClip keeps 72.6 % under ALIE, IPM and Min-Max (clean:
  74.2 %), while CClip drops to 38 % and 27 % under ALIE and Min-Max. With 8 of 20 clients Byzantine, NCF + CClip
  keeps 74.1 % and the baselines fall to 11–22 %.

![Accuracy heatmap under DP](results/figures/heatmap_dp.png)

![Learning curves under DP](results/figures/curves_dp.png)

<details>
<summary><b>Ablations: privacy level, heterogeneity, Byzantine fraction, test calibration</b></summary>

![Accuracy vs. privacy budget](results/figures/epsilon.png)

![Effect of data heterogeneity](results/figures/heterogeneity.png)

![Effect of the Byzantine fraction](results/figures/byzfrac.png)

![False-rejection calibration](results/figures/fpr.png)

</details>

Full tables, including the non-DP grid and per-attack detection rates, are in [`results/tables/`](results/tables)
and discussed in the [technical report](docs/REPORT.md).

## How it works

Under client-side DP-SGD (`K` local steps, learning rate `η`, clip norm `C`, noise multiplier `σ`, expected batch
size `B`), every honest model delta decomposes **exactly** as

```
Δ = S + N,   N ~ 𝒩(0, s²I),   s = η·√K·σ·C / B   (public),   ‖S‖ ≤ R = η·K·C·(1 + 5/√B)   (w.h.p.)
```

NCF applies three tests and then passes the survivors to the inner rule:

| Test | Rejects when | Guarantee |
|---|---|---|
| Upper energy | `‖Δᵢ‖ > s·χ_hi + R` | rigorous (triangle inequality) |
| Lower energy | `‖Δᵢ‖ < s·χ_lo − κR` | rigorous (`κ=1`) or Anderson's inequality (`κ=0`) |
| Collusion | closest-pair-first maximal matching on pairs closer than `√2·s·χ_lo' − 2κR` | removes ≤ 1 honest per Byzantine |

Bonferroni thresholds bound the false-rejection probability by `2α` per round. Proofs and the full design
discussion are in [`docs/REPORT.md`](docs/REPORT.md).

## Quickstart

```bash
git clone https://github.com/04bholagupta-lgtm/fedshield && cd fedshield
python -m pip install -e ".[dev]"        # numpy + scipy (+ pytest, matplotlib, ruff for dev)
pytest -q                                 # ~90 tests, < 15 s, fully offline
python examples/quickstart.py             # 1-minute tour on an offline synthetic task
python examples/live_demo.py --rounds 40  # 6 federations side by side on Fashion-MNIST, live
```

**Run a single experiment.** Fashion-MNIST is downloaded once and MD5-verified:

```bash
fedshield run --dataset fashion_mnist --rounds 100 --dp --target-epsilon 2 \
              --attack alie --aggregator ncf+cclip
```

**Privacy calculator.** Compute ε for a given σ, or calibrate σ for a target ε:

```bash
fedshield privacy --q 0.01 --steps 1000 --sigma 1.1
fedshield privacy --q 0.01 --steps 1000 --target-epsilon 2
```

**Python API:**

```python
from fedshield import ExperimentConfig, run_experiment
res = run_experiment(ExperimentConfig(dataset="fashion_mnist", dp=True, target_epsilon=2.0,
                                      attack="minmax", aggregator="ncf+trimmed_mean"))
print(res["final_acc"], res["epsilon"], res["detection"])
```

**Aggregators** (combine freely as `[ncf+][bucketS+]<rule>`):
`mean`, `median`, `trimmed_mean`, `krum`, `multikrum`, `bulyan`, `geomed`, `cclip`, `fltrust`.

**Attacks** (append `+mimic` for the adaptive variant):
`none`, `signflip`, `gaussian`, `labelflip`, `alie`, `ipm`, `minmax`, `minsum`.

## Reproducing every number

```bash
bash experiments/run_all.sh 8      # 7 resumable sweeps → results/raw/*.jsonl (≈ 34 CPU-hours)
python experiments/analyze.py      # → results/tables/*.md, results/figures/*.png, results/summary.json
```

Each sweep is a JSON grid in [`experiments/specs/`](experiments/specs). Results are appended one line per run and
keyed by a config hash, so an interrupted sweep resumes where it stopped. The raw logs behind this README are
committed in [`results/raw/`](results/raw).

## Correctness: what the tests verify

| Component | Verified against |
|---|---|
| MLP gradients | central finite differences (ReLU/tanh, 1–3 layers) |
| Ghost-norm per-example clipping | explicit per-example gradients |
| RDP of the sampled Gaussian | **independent numerical integration** of the Rényi divergence |
| RDP → (ε, δ) conversion | **soundness and tightness** vs the exact analytic Gaussian mechanism (Balle & Wang, 2018) |
| σ calibration | round trip ε(σ(ε*)) ≤ ε* |
| Krum / Bulyan / GeoMed / CClip / … | outlier resistance; GeoMed vs a numerical optimum |
| ALIE / Min-Max / Min-Sum | paper formulas; Min-Max `γ` is feasible **and** maximal |
| NCF | zero false rejections on honest DP updates; neutralises ALIE/IPM/Min-Max; bridge and framing attacks; matching guarantee (randomised property test) |
| End-to-end | determinism given a seed, privacy budget respected, sweep resume |

CI runs lint, the test suite and an offline DP smoke run on Ubuntu and Windows with Python 3.10 and 3.12.

## Repository layout

```
src/fedshield/
  models.py       NumPy MLP, flat params, ghost-norm per-example clipping
  privacy.py      RDP accountant (sampled Gaussian), (ε,δ) conversion, σ calibration
  client.py       local SGD / DP-SGD (Poisson sampling), public noise constants
  attacks.py      omniscient colluding attacks + adaptive noise mimicry
  aggregators.py  9 robust rules, bucketing, Noise-Consistency Filter
  simulation.py   end-to-end federated simulation + detection metrics
  sweep.py, cli.py
experiments/      sweep specs, run_all.sh, analyze.py (all tables/figures)
results/          raw JSONL logs, tables, figures, summary.json
docs/REPORT.md    technical report: theory, proofs, full results, limitations
tests/            ~90 tests
```

## Limitations (read before citing)

* **Adaptive noise mimicry (ALIE†, IPM†) evades NCF.** NCF then falls back to the inner rule. It raises the bar but does not
  close the problem.
* **The energy budget `≈ d·s²` can carry a deterministic offset.** A single surviving Min-Max-style vector is
  indistinguishable from one noise draw by any rotation-invariant test. Temporal tests (persistent bias across
  rounds) are the natural next step.
* **Scope of the evaluation.** We study cross-silo FL with full participation, an MLP on Fashion-MNIST, and 20
  clients. Larger models and cross-device sampling are future work.
* **The heuristic lower test assumes `S ⟂ N`.** Its calibration is checked empirically; the rigorous variant needs
  no assumption but loses power at weak privacy levels.

## Citation

```bibtex
@software{fedshield2026,
  title  = {FedShield: Byzantine-Robust, Differentially Private Federated Learning
            and the Noise-Consistency Filter},
  year   = {2026},
  url    = {https://github.com/04bholagupta-lgtm/fedshield}
}
```

## Key references

Abadi et al. *Deep Learning with Differential Privacy*, CCS 2016 · Mironov, Talwar & Zhang. *Rényi DP of the
Sampled Gaussian Mechanism*, 2019 · Balle et al. *Hypothesis Testing Interpretations and Rényi DP*, AISTATS 2020 ·
Blanchard et al. *Krum*, NeurIPS 2017 · Yin et al. *Byzantine-Robust Distributed Learning*, ICML 2018 ·
El Mhamdi et al. *Bulyan*, ICML 2018 · Pillutla et al. *Robust Aggregation for FL (RFA)*, IEEE TSP 2022 ·
Karimireddy et al. *Centered Clipping*, ICML 2021 · Karimireddy et al. *Bucketing*, ICLR 2022 · Cao et al.
*FLTrust*, NDSS 2021 · Baruch et al. *A Little Is Enough*, NeurIPS 2019 · Xie et al. *IPM*, UAI 2020 ·
Shejwalkar & Houmansadr. *Min-Max/Min-Sum*, NDSS 2021 · Guerraoui et al. *DP and Byzantine Resilience in SGD:
Do They Add Up?*, PODC 2021 · Allouah et al. *The Privacy-Robustness-Utility Trilemma*, ICML 2023 ·
Anderson. *The integral of a symmetric unimodal function over a symmetric convex set*, Proc. AMS 1955 ·
Hsu et al. *Non-IID Data and Federated Visual Classification*, 2019.
