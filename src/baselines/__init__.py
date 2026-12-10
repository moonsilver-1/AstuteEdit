"""Strictly causal streaming baselines for IEEE IoT-J AMI/CPS benchmarks."""

from src.baselines.anomaly_transformer import AnomalyTransformerBaseline
from src.baselines.base import BaseStreamingBaseline
from src.baselines.catch import CATCHBaseline
from src.baselines.claf import CLAFBaseline
from src.baselines.dyedge_gat import DyEdgeGATBaseline
from src.baselines.gdn import GDNBaseline
from src.baselines.mamba_diff import MambaDiffBaseline
from src.baselines.mod_aakr import ModAAKRBaseline
from src.baselines.modern_tcn import ModernTCNBaseline
from src.baselines.naive_online_tta import NaiveOnlineTTABaseline
from src.baselines.saits import SAITSBaseline
from src.baselines.statistical import RobustZSubPCA
from src.baselines.tran_ad import TranADBaseline

BASELINE_REGISTRY = {
    "RobustZ_SubPCA": RobustZSubPCA,
    "ModAAKR": ModAAKRBaseline,
    "ModernTCN": ModernTCNBaseline,
    "GDN": GDNBaseline,
    "DyEdgeGAT": DyEdgeGATBaseline,
    "TranAD": TranADBaseline,
    "AnomalyTransformer": AnomalyTransformerBaseline,
    "SAITS": SAITSBaseline,
    "CATCH": CATCHBaseline,
    "MambaDiff": MambaDiffBaseline,
    "CLAF": CLAFBaseline,
    "NaiveOnlineTTA": NaiveOnlineTTABaseline,
}


def build_baseline(name: str, n_channels: int, **kwargs) -> BaseStreamingBaseline:
    if name not in BASELINE_REGISTRY:
        raise KeyError(f"Unknown baseline {name!r}. Available: {list(BASELINE_REGISTRY.keys())}")
    return BASELINE_REGISTRY[name](n_channels=n_channels, **kwargs)


__all__ = [
    "BASELINE_REGISTRY",
    "build_baseline",
    "BaseStreamingBaseline",
    "RobustZSubPCA",
    "ModAAKRBaseline",
    "ModernTCNBaseline",
    "GDNBaseline",
    "DyEdgeGATBaseline",
    "TranADBaseline",
    "AnomalyTransformerBaseline",
    "SAITSBaseline",
    "CATCHBaseline",
    "MambaDiffBaseline",
    "CLAFBaseline",
    "NaiveOnlineTTABaseline",
]
