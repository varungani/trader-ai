"""
TraderAI Strategy Registry
Manages active tournament strategies with dynamic plug-and-play registration.
"""
from __future__ import annotations

from typing import Dict, List, Optional
from engine.strategies.base import BaseStrategy
from engine.strategies.implementations import (
    ApexCompounderStrategy,
    Conviction2SlotStrategy,
    ApexMonster1SlotStrategy,
    HyperDNA1SlotStrategy,
    EDA2SlotDeadCutStrategy,
    DNA2SlotHighWinStrategy,
    Quick7PctRotateStrategy,
    Phase7EX1Strategy,
    Phase7_10WR12Strategy,
    MLBag5E20Strategy,
    MLBag5ThrustStrategy,
)


class StrategyRegistry:
    """Registry maintaining active algorithmic strategies for the tournament."""

    def __init__(self):
        self._strategies: Dict[str, BaseStrategy] = {}

    def register(self, strategy: BaseStrategy) -> None:
        self._strategies[strategy.key] = strategy

    def get(self, key: str) -> Optional[BaseStrategy]:
        return self._strategies.get(key)

    def all(self) -> List[BaseStrategy]:
        return list(self._strategies.values())

    @classmethod
    def create_default(cls) -> StrategyRegistry:
        reg = cls()
        core_classes = [
            ApexCompounderStrategy,
            Conviction2SlotStrategy,
            ApexMonster1SlotStrategy,
        ]
        # Technique B: Quant EDA Shortlist (Tracks 6 - 8)
        for strat_cls in core_classes:
            reg.register(strat_cls(legacy_mode=False))

        # Technique A: Legacy Shortlist Twins (Tracks 6A - 8A, Telegram-muted A/B benchmarks)
        for strat_cls in core_classes:
            reg.register(strat_cls(legacy_mode=True))

        # Technique C & Quick-7.5% Elite Compounders (Tracks 10, 11, 13, 16, Muted)
        for challenger_cls in (
            HyperDNA1SlotStrategy,
            EDA2SlotDeadCutStrategy,
            DNA2SlotHighWinStrategy,
            Quick7PctRotateStrategy,
            Phase7EX1Strategy,
            Phase7_10WR12Strategy,
            MLBag5E20Strategy,
            MLBag5ThrustStrategy,
        ):
            reg.register(challenger_cls(legacy_mode=False))

        return reg


# Default global instance
default_registry = StrategyRegistry.create_default()
