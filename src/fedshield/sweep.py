"""Resumable, parallel grid sweeps.

A sweep spec is JSON::

    {"base": {...ExperimentConfig fields...},
     "grid": {"aggregator": ["mean", "median"], "attack": ["alie", "ipm"], "seed": [0, 1]},
     "exclude": [{"aggregator": "fltrust", "dp": false}]}       # optional

Every grid point is ``base`` updated with one combination. Results are
appended to a JSON-lines file as they finish; re-running skips configurations
whose ``key`` is already present, so interrupted sweeps resume for free.
"""

from __future__ import annotations

import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from .simulation import ExperimentConfig


def expand(spec: dict) -> list[ExperimentConfig]:
    base = spec.get("base", {})
    grid = spec.get("grid", {})
    excludes = spec.get("exclude", [])
    keys = list(grid)
    configs = []
    for combo in itertools.product(*(grid[k] for k in keys)):
        point = dict(zip(keys, combo))
        if any(all(point.get(k, base.get(k)) == v for k, v in ex.items()) for ex in excludes):
            continue
        merged = {**base, **point}
        # kwargs precedence: base < per-name defaults < explicit grid value
        for kind in ("aggregator", "attack"):
            merged[f"{kind}_kwargs"] = {
                **base.get(f"{kind}_kwargs", {}),
                **spec.get(f"{kind}_kwargs_by_name", {}).get(merged.get(kind, ""), {}),
                **point.get(f"{kind}_kwargs", {}),
            }
        configs.append(ExperimentConfig.from_dict(merged))
    return configs


def _worker(cfg_dict: dict) -> dict:
    from .simulation import run_experiment  # imported in the (single-threaded) child
    return run_experiment(ExperimentConfig.from_dict(cfg_dict))


def _done_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    keys = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                keys.add(json.loads(line)["key"])
    return keys


def run_sweep(spec: dict, out_path: str | os.PathLike, workers: int = 1, quiet: bool = False) -> int:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    configs = expand(spec)
    done = _done_keys(out)
    todo = [c for c in configs if c.key() not in done]
    if not quiet:
        print(f"sweep: {len(configs)} configs, {len(configs) - len(todo)} already done, {len(todo)} to run",
              file=sys.stderr)
    if not todo:
        return 0
    # One BLAS thread per process: avoids oversubscription with many workers.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    finished = 0
    with open(out, "a", encoding="utf-8") as fh:
        if workers <= 1:
            results = (_worker(c.to_dict()) for c in todo)
            for res in results:
                fh.write(json.dumps(res) + "\n")
                fh.flush()
                finished += 1
                if not quiet:
                    _report(res, finished, len(todo))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_worker, c.to_dict()) for c in todo]
                for fut in as_completed(futures):
                    res = fut.result()
                    fh.write(json.dumps(res) + "\n")
                    fh.flush()
                    finished += 1
                    if not quiet:
                        _report(res, finished, len(todo))
    return finished


def _report(res: dict, i: int, n: int) -> None:
    c = res["config"]
    eps = f" eps={res['epsilon']:.2f}" if res.get("epsilon") is not None else ""
    print(f"[{i:4d}/{n}] {c['aggregator']:>20s} | {c['attack']:<14s} dp={c['dp']!s:<5} seed={c['seed']}"
          f" -> acc={res['final_acc']:.4f}{eps} ({res['runtime_sec']:.1f}s)", file=sys.stderr, flush=True)
