"""End-to-end federated simulation: data → clients → attack → aggregation → metrics."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .aggregators import AggregationContext, make_aggregator
from .attacks import AttackContext, make_attack
from .client import Client, DPConfig, LocalTrainingConfig
from .data import Dataset, dirichlet_partition, iid_partition, load_dataset, stratified_subset
from .models import MLP
from .privacy import calibrate_noise_multiplier


@dataclass
class ExperimentConfig:
    # data
    dataset: str = "fashion_mnist"
    data_dir: str | None = None
    train_subset: int | None = None
    partition: str = "dirichlet"          # "dirichlet" | "iid"
    dirichlet_alpha: float = 0.5
    # model
    hidden: tuple[int, ...] = (64,)
    activation: str = "relu"
    # federation
    num_clients: int = 20
    num_byzantine: int = 4
    clients_per_round: int | None = None  # None = full participation (cross-silo)
    rounds: int = 50
    local_steps: int = 10
    batch_size: int = 32
    lr: float = 0.1
    server_lr: float = 1.0
    # differential privacy (client-side DP-SGD)
    dp: bool = False
    noise_multiplier: float | None = None
    target_epsilon: float | None = None
    clip_norm: float = 1.0
    delta: float = 1e-5
    # robustness
    aggregator: str = "mean"
    aggregator_kwargs: dict = field(default_factory=dict)
    attack: str = "none"
    attack_kwargs: dict = field(default_factory=dict)
    root_size: int = 100                  # FLTrust server root set
    # bookkeeping
    eval_every: int = 5
    seed: int = 0

    def __post_init__(self) -> None:
        self.hidden = tuple(int(h) for h in self.hidden)
        if not 0 <= self.num_byzantine < self.num_clients:
            raise ValueError("need 0 <= num_byzantine < num_clients")
        if self.partition not in ("dirichlet", "iid"):
            raise ValueError("partition must be 'dirichlet' or 'iid'")
        if self.clients_per_round is not None and not 1 <= self.clients_per_round <= self.num_clients:
            raise ValueError("clients_per_round must be in [1, num_clients]")
        if self.dp and (self.noise_multiplier is None) == (self.target_epsilon is None):
            raise ValueError("with dp=True set exactly one of noise_multiplier / target_epsilon")

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["hidden"] = list(self.hidden)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> ExperimentConfig:
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**d)

    def key(self) -> str:
        """Stable hash identifying this configuration (used to resume sweeps)."""
        blob = json.dumps({k: v for k, v in self.to_dict().items() if k != "data_dir"}, sort_keys=True)
        return hashlib.sha1(blob.encode()).hexdigest()[:16]


def _resolve_noise(cfg: ExperimentConfig, client_sizes: list[int]) -> float | None:
    if not cfg.dp:
        return None
    if cfg.noise_multiplier is not None:
        return float(cfg.noise_multiplier)
    # Calibrate for the worst-case client (largest sampling rate) and assume, conservatively,
    # that it participates in every round (no amplification-by-client-sampling is claimed).
    q_max = min(1.0, cfg.batch_size / min(client_sizes))
    return _calibrate_cached(float(cfg.target_epsilon), float(cfg.delta), q_max, cfg.rounds * cfg.local_steps)


@functools.lru_cache(maxsize=1024)
def _calibrate_cached(target_epsilon: float, delta: float, q: float, steps: int) -> float:
    # pure function of its arguments: caching across runs in one worker cannot change results
    return calibrate_noise_multiplier(target_epsilon, delta, q, steps)


def run_experiment(cfg: ExperimentConfig, dataset: Dataset | None = None,
                   log: Callable[[str], None] | None = None) -> dict:
    """Run one federated training experiment and return a JSON-serialisable result."""
    t0 = time.perf_counter()
    seeds = np.random.SeedSequence(cfg.seed).spawn(9)
    (data_rng, part_rng, init_rng, byz_rng, sample_rng,
     attack_rng, agg_rng, perm_rng, root_rng) = (np.random.default_rng(s) for s in seeds)
    client_seeds = np.random.SeedSequence([cfg.seed, 7919]).spawn(cfg.num_clients)

    ds = dataset if dataset is not None else load_dataset(cfg.dataset, cfg.data_dir, seed=cfg.seed)
    X, y = ds.X_train, ds.y_train
    if cfg.train_subset is not None:
        sub = stratified_subset(y, cfg.train_subset, data_rng)
        X, y = X[sub], y[sub]

    base_aggregator = cfg.aggregator.split("+")[-1]
    root_X = root_y = None
    if base_aggregator == "fltrust":
        root = stratified_subset(y, cfg.root_size, data_rng)
        mask = np.ones(len(y), dtype=bool)
        mask[root] = False
        root_X, root_y = X[root], y[root]
        X, y = X[mask], y[mask]

    if cfg.partition == "iid":
        parts = iid_partition(len(y), cfg.num_clients, part_rng)
    else:
        parts = dirichlet_partition(y, cfg.num_clients, cfg.dirichlet_alpha, part_rng,
                                    min_size=max(cfg.batch_size, 10))

    model = MLP((ds.num_features, *cfg.hidden, ds.num_classes), cfg.activation)
    sigma = _resolve_noise(cfg, [len(p) for p in parts])
    dp_cfg = DPConfig(sigma, cfg.clip_norm, cfg.delta) if cfg.dp else None
    local_cfg = LocalTrainingConfig(cfg.lr, cfg.local_steps, cfg.batch_size, dp_cfg)
    clients = [Client(i, X[p], y[p], model, local_cfg, np.random.default_rng(client_seeds[i]))
               for i, p in enumerate(parts)]
    root_client = None
    if root_X is not None:  # the server trains on its own clean data without DP
        root_client = Client(-1, root_X, root_y, model,
                             LocalTrainingConfig(cfg.lr, cfg.local_steps, cfg.batch_size, None), root_rng)

    byzantine = set(byz_rng.choice(cfg.num_clients, size=cfg.num_byzantine, replace=False).tolist())
    attack = make_attack(cfg.attack, **cfg.attack_kwargs)
    aggregator = make_aggregator(cfg.aggregator, **dict(cfg.aggregator_kwargs))
    noise_std = local_cfg.update_noise_std()
    signal_bound = local_cfg.update_signal_bound()

    params = model.init_params(init_rng)
    m = cfg.clients_per_round or cfg.num_clients
    f_assumed = cfg.num_byzantine if m == cfg.num_clients else math.ceil(m * cfg.num_byzantine / cfg.num_clients)

    history: list[dict] = []
    det = {"byz_seen": 0, "byz_rejected": 0, "honest_seen": 0, "honest_rejected": 0,
           "byz_surviving_per_round": []}
    diverged = False
    for rnd in range(1, cfg.rounds + 1):
        if m == cfg.num_clients:
            participants = list(range(cfg.num_clients))
        else:
            participants = sorted(sample_rng.choice(cfg.num_clients, size=m, replace=False).tolist())
        honest_ids = [i for i in participants if i not in byzantine]
        byz_ids = [i for i in participants if i in byzantine]

        honest = np.stack([clients[i].local_update(params) for i in honest_ids])
        if byz_ids:
            own = None
            if attack.needs_own_update:
                own = np.stack([
                    clients[i].local_update(
                        params,
                        labels=attack.poison_labels(clients[i].y, ds.num_classes) if attack.poisons_labels else None)
                    for i in byz_ids])
            actx = AttackContext(len(participants), len(byz_ids), ds.num_classes, noise_std)
            malicious = attack.craft(honest, own, actx, attack_rng)
            updates = np.vstack([honest, malicious])
        else:
            updates = honest
        is_byz = np.array([False] * len(honest_ids) + [True] * len(byz_ids))
        order = perm_rng.permutation(len(updates))  # the server sees updates in random order
        updates, is_byz = updates[order], is_byz[order]

        ctx = AggregationContext(
            num_byzantine=f_assumed, rng=agg_rng,
            server_update=root_client.local_update(params) if root_client is not None else None,
            dp_noise_std=noise_std, dp_signal_bound=signal_bound)
        aggregate = aggregator(updates, ctx)
        params = params + cfg.server_lr * aggregate

        if "ncf_rejected_energy" in ctx.info:
            rejected = np.zeros(len(updates), dtype=bool)
            idx = np.asarray(ctx.info["ncf_rejected_energy"] + ctx.info["ncf_rejected_duplicate"], dtype=int)
            index_map = np.asarray(ctx.info.get("index_map", np.arange(len(updates))), dtype=int)
            rejected[index_map[idx]] = True
            rejected[ctx.info.get("nonfinite_rejected", [])] = True
            det["byz_seen"] += int(is_byz.sum())
            det["byz_rejected"] += int((rejected & is_byz).sum())
            det["honest_seen"] += int((~is_byz).sum())
            det["honest_rejected"] += int((rejected & ~is_byz).sum())
            det["byz_surviving_per_round"].append(int((~rejected & is_byz).sum()))

        if not np.all(np.isfinite(params)):
            diverged = True
        if diverged or rnd % cfg.eval_every == 0 or rnd == cfg.rounds:
            loss, acc = model.evaluate(params, ds.X_test, ds.y_test)
            history.append({"round": rnd, "test_loss": loss, "test_acc": acc})
            if log:
                log(f"[{cfg.aggregator:>18s} | {cfg.attack:<14s}] round {rnd:4d}  acc={acc:.4f}  loss={loss:.4f}")
        if diverged:
            break

    honest_eps = [clients[i].epsilon() for i in range(cfg.num_clients) if i not in byzantine]
    result = {
        "key": cfg.key(),
        "config": cfg.to_dict(),
        "history": history,
        "final_acc": history[-1]["test_acc"],
        "final_loss": history[-1]["test_loss"],
        "diverged": diverged,
        "num_params": model.num_params,
        "client_sizes": [len(p) for p in parts],
        "noise_multiplier": sigma,
        "epsilon": max(honest_eps) if cfg.dp else None,
        "dp_update_noise_std": noise_std,
        "dp_signal_bound": signal_bound if cfg.dp else None,
        "runtime_sec": time.perf_counter() - t0,
    }
    if det["byz_seen"] + det["honest_seen"] > 0:
        result["detection"] = {
            "tpr": det["byz_rejected"] / det["byz_seen"] if det["byz_seen"] else None,
            "fpr": det["honest_rejected"] / det["honest_seen"] if det["honest_seen"] else None,
            "mean_byz_surviving": float(np.mean(det["byz_surviving_per_round"])),
        }
    return result
