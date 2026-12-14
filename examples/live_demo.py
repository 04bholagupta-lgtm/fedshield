"""Live side-by-side demo on Fashion-MNIST: what an attack does, and what NCF does about it.

    python examples/live_demo.py [--rounds 40] [--epsilon 2]

Runs six federations in parallel (20 silos, 4 of them malicious, client-side
DP-SGD) and prints test accuracy every few rounds as they train.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import Manager

SCENARIOS = [
    ("clean (no attack), FedAvg", "mean", "none"),
    ("ALIE attack, FedAvg", "mean", "alie"),
    ("ALIE attack, trimmed mean", "trimmed_mean", "alie"),
    ("ALIE attack, NCF + CClip", "ncf+cclip", "alie"),
    ("adaptive ALIE (mimic), NCF+CClip", "ncf+cclip", "alie+mimic"),
    ("adaptive ALIE (mimic), NCF+MultiKrum", "ncf+multikrum", "alie+mimic"),
]


def _run(idx: int, aggregator: str, attack: str, rounds: int, eps: float, every: int, queue) -> dict:
    from fedshield.simulation import ExperimentConfig, run_experiment

    def log(msg: str) -> None:  # "[agg | attack] round   10  acc=0.7123  loss=..."
        parts = msg.split()
        rnd = int(parts[parts.index("round") + 1])
        acc = float(msg.split("acc=")[1].split()[0])
        queue.put((idx, rnd, acc))

    cfg = ExperimentConfig(dataset="fashion_mnist", rounds=rounds, local_steps=10, batch_size=64, lr=0.1,
                           num_clients=20, num_byzantine=4, dp=True, target_epsilon=eps,
                           aggregator=aggregator, attack=attack, eval_every=every, seed=0)
    res = run_experiment(cfg, log=log)
    det = res.get("detection") if aggregator.startswith("ncf+") and attack != "none" else None
    return {"idx": idx, "acc": res["final_acc"], "eps": res["epsilon"], "det": det}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--epsilon", type=float, default=2.0)
    ap.add_argument("--every", type=int, default=5)
    args = ap.parse_args()
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

    print(f"Fashion-MNIST | 20 silos, 4 malicious | DP-SGD eps={args.epsilon} | {args.rounds} rounds\n")
    names = [s[0] for s in SCENARIOS]
    for i, name in enumerate(names):
        print(f"  [{i + 1}] {name}")
    print("\nround  " + " | ".join(f"[{i + 1}]".center(6) for i in range(len(names))))
    latest: dict[int, dict[int, float]] = {i: {} for i in range(len(names))}
    printed = set()
    t0 = time.time()
    with Manager() as mgr:
        q = mgr.Queue()
        with ProcessPoolExecutor(len(SCENARIOS)) as pool:
            futs = [pool.submit(_run, i, agg, atk, args.rounds, args.epsilon, args.every, q)
                    for i, (_, agg, atk) in enumerate(SCENARIOS)]
            while not all(f.done() for f in futs) or not q.empty():
                try:
                    idx, rnd, acc = q.get(timeout=0.5)
                except Exception:
                    continue
                latest[idx][rnd] = acc
                for r in sorted({r for d in latest.values() for r in d}):
                    if r not in printed and all(r in latest[i] for i in latest):
                        printed.add(r)
                        print(f"{r:5d}  " + " | ".join(f"{100 * latest[i][r]:5.1f}%" for i in latest), flush=True)
            results = sorted((f.result() for f in futs), key=lambda d: d["idx"])

    print(f"\nfinished in {time.time() - t0:.0f}s\n")
    for (name, _, _), res in zip(SCENARIOS, results):
        det = res["det"]
        extra = ""
        if det:
            extra = (f"\n        malicious updates surviving NCF: {det['mean_byz_surviving']:.2f}/4 per round,"
                     f" honest updates wrongly rejected: {100 * det['fpr']:.2f}%")
        print(f"  [{res['idx'] + 1}] {name:36s} final acc {100 * res['acc']:5.1f}%  (eps={res['eps']:.2f}){extra}")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
