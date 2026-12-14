import json

import numpy as np
import pytest

from fedshield.cli import main
from fedshield.data import make_synthetic
from fedshield.simulation import ExperimentConfig, run_experiment
from fedshield.sweep import expand, run_sweep

DS = make_synthetic(seed=0)
BASE = dict(dataset="synthetic", rounds=25, local_steps=5, batch_size=16, num_clients=10,
            num_byzantine=2, eval_every=25)


def run(**kw):
    return run_experiment(ExperimentConfig(**{**BASE, **kw}), dataset=DS)


def test_learns_without_attack():
    res = run(attack="none", aggregator="mean")
    assert res["final_acc"] > 0.7  # chance is 0.1


def test_deterministic_given_seed():
    a, b = run(attack="alie", aggregator="cclip", seed=5), run(attack="alie", aggregator="cclip", seed=5)
    assert a["history"] == b["history"]
    c = run(attack="alie", aggregator="cclip", seed=6)
    assert c["history"] != a["history"]


def test_mean_breaks_under_attack_but_median_survives():
    broken = run(attack="gaussian", aggregator="mean", attack_kwargs={"scale": 1000.0})
    robust = run(attack="gaussian", aggregator="median", attack_kwargs={"scale": 1000.0})
    assert broken["final_acc"] < 0.4 and robust["final_acc"] > 0.6


def test_dp_target_epsilon_is_respected_and_ncf_detects():
    res = run(dp=True, target_epsilon=8.0, attack="alie", aggregator="ncf+trimmed_mean")
    assert res["epsilon"] <= 8.0 + 1e-6
    assert res["noise_multiplier"] > 0
    det = res["detection"]
    assert det["fpr"] == 0.0 and det["mean_byz_surviving"] <= 1.0


def test_fltrust_runs_with_root_data():
    res = run(attack="signflip", aggregator="fltrust")
    assert 0.0 <= res["final_acc"] <= 1.0


def test_partial_participation():
    res = run(clients_per_round=5, attack="ipm", aggregator="trimmed_mean")
    assert res["final_acc"] > 0.3


def test_config_validation_and_roundtrip():
    cfg = ExperimentConfig(**BASE)
    assert ExperimentConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))).key() == cfg.key()
    with pytest.raises(ValueError):
        ExperimentConfig(dp=True)  # needs noise_multiplier or target_epsilon
    with pytest.raises(ValueError):
        ExperimentConfig.from_dict({"bogus": 1})
    with pytest.raises(ValueError):
        ExperimentConfig(num_clients=4, num_byzantine=4)


def test_sweep_expand_and_resume(tmp_path):
    spec = {"base": {**BASE, "rounds": 3, "eval_every": 3},
            "grid": {"aggregator": ["mean", "median"], "attack": ["none", "ipm"]},
            "exclude": [{"aggregator": "mean", "attack": "ipm"}],
            "attack_kwargs_by_name": {"ipm": {"epsilon": 0.5}}}
    configs = expand(spec)
    assert len(configs) == 3
    assert [c.attack_kwargs for c in configs if c.attack == "ipm"] == [{"epsilon": 0.5}]
    out = tmp_path / "res.jsonl"
    assert run_sweep(spec, out, workers=1, quiet=True) == 3
    assert run_sweep(spec, out, workers=1, quiet=True) == 0  # resumed: nothing left
    assert len(out.read_text().strip().splitlines()) == 3


def test_cli_privacy(capsys):
    assert main(["privacy", "--q", "0.01", "--steps", "1000", "--sigma", "1.0"]) == 0
    eps = json.loads(capsys.readouterr().out)["epsilon"]
    assert 0 < eps < 10
    assert main(["privacy", "--q", "0.01", "--steps", "1000", "--target-epsilon", f"{eps}"]) == 0
    sigma = json.loads(capsys.readouterr().out)["noise_multiplier"]
    assert np.isclose(sigma, 1.0, atol=1e-3)
