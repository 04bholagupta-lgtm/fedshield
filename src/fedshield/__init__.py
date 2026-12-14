"""FedShield: Byzantine-robust, differentially private federated learning.

A research framework for studying the interaction of client-side differential
privacy (DP-SGD with Rényi accounting), statistical heterogeneity (Dirichlet
label skew) and Byzantine robustness (omniscient, colluding attackers) — plus
the Noise-Consistency Filter, which turns the public structure of DP noise into
a robustness signal.
"""

from .aggregators import AggregationContext, NoiseConsistencyFilter, make_aggregator
from .attacks import make_attack
from .client import Client, DPConfig, LocalTrainingConfig
from .models import MLP
from .privacy import RDPAccountant, calibrate_noise_multiplier, compute_epsilon
from .simulation import ExperimentConfig, run_experiment

__version__ = "0.1.0"

__all__ = [
    "MLP",
    "AggregationContext",
    "Client",
    "DPConfig",
    "ExperimentConfig",
    "LocalTrainingConfig",
    "NoiseConsistencyFilter",
    "RDPAccountant",
    "calibrate_noise_multiplier",
    "compute_epsilon",
    "make_aggregator",
    "make_attack",
    "run_experiment",
]
