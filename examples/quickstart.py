"""Five-minute tour of the FedShield API (runs offline on the synthetic task).

    python examples/quickstart.py

1. how much privacy does a DP-SGD schedule give?
2. what does a stealthy attack (ALIE) do to private federated training?
3. what happens when the server checks the public DP-noise fingerprint (NCF)?
4. and what happens against an adaptive attacker that mimics the noise?
"""

from fedshield import ExperimentConfig, compute_epsilon, run_experiment
from fedshield.data import make_synthetic

# 1) privacy accounting: 1 000 DP-SGD steps at sampling rate 1 %, noise multiplier 1.1
eps = compute_epsilon(q=0.01, noise_multiplier=1.1, steps=1000, delta=1e-5)
print(f"[privacy] q=0.01, sigma=1.1, 1000 steps  ->  ({eps:.2f}, 1e-5)-DP\n")

ds = make_synthetic(seed=0)  # offline 10-class task; use dataset="fashion_mnist" for the real benchmark
base = dict(dataset="synthetic", rounds=40, local_steps=5, batch_size=16, num_clients=20, num_byzantine=4,
            dp=True, target_epsilon=4.0, eval_every=40)

for title, aggregator, attack in [
    ("clean federation, plain averaging        ", "mean", "none"),
    ("ALIE attack, plain averaging             ", "mean", "alie"),
    ("ALIE attack, centered clipping           ", "cclip", "alie"),
    ("ALIE attack, NCF + centered clipping     ", "ncf+cclip", "alie"),
    ("adaptive ALIE (noise mimicry), NCF+CClip ", "ncf+cclip", "alie+mimic"),
]:
    res = run_experiment(ExperimentConfig(**base, aggregator=aggregator, attack=attack), dataset=ds)
    det = res.get("detection")
    extra = (f"  | Byzantine votes surviving/round: {det['mean_byz_surviving']:.2f} (of 4),"
             f" honest false rejections: {100 * det['fpr']:.1f}%") if det else ""
    print(f"{title} acc = {100 * res['final_acc']:5.1f}%   eps = {res['epsilon']:.2f}{extra}")
