from __future__ import annotations

import inspect

import torch.nn as nn

from .baselines import MomeniTransformer, Type2Branch, TypeNet
from .common import DomainHead, MTMHead
from .conformer_lite import ConformerLite

MODELS = {"conformer_lite": ConformerLite, "type2branch": Type2Branch, "typenet": TypeNet,
          "momeni_transformer": MomeniTransformer}


def build_model(cfg: dict) -> nn.Module:
    cfg = dict(cfg)
    kind = cfg.pop("type")
    if kind not in MODELS:
        raise ValueError(f"unknown model type {kind!r}; choose from {sorted(MODELS)}")
    if "conv_channels" in cfg:
        cfg["conv_channels"] = tuple(cfg["conv_channels"])
    cls = MODELS[kind]
    # configs inherit from base.yaml, so drop keys that belong to other architectures
    accepted = {n for n, p in inspect.signature(cls.__init__).parameters.items()
                if n != "self" and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
    return cls(**{k: v for k, v in cfg.items() if k in accepted})


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = ["build_model", "count_parameters", "ConformerLite", "Type2Branch", "TypeNet", "DomainHead", "MTMHead"]
