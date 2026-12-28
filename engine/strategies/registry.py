"""
TraderAI Strategy Registry
Maintains the lean Core 4 verified tournament roster:
  - Track 17 (Phase 7 EX1): S2+R1 3-Slot Late9 + Daily 20-EMA [Non-ML Baseline]
  - Track 18 (Phase 7 R12): S2+R1 2-Slot Late9 + 10W EMA + +12->5% Ratchet [Non-ML ₹20k Fit]
  - Track 19 (ML Bag5 G4):  Full-EQ 3-Slot + G4 Shield + 20-EMA + GOLDBEES ETF
  - Track 20 (ML Bag5 C1T): Full-EQ 3-Slot + Zweig Thrust + 20-EMA + GOLDBEES ETF
"""
from __future__ import annotations

from typing import Dict, List, Optional
from engine.strategies.base import BaseStrategy
from engine.strategies.implementations import (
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
        for strat_cls in (
            Phase7EX1Strategy,
            Phase7_10WR12Strategy,
            MLBag5E20Strategy,
            MLBag5ThrustStrategy,
        ):
            reg.register(strat_cls(legacy_mode=False))
        return reg


# Default global instance
default_registry = StrategyRegistry.create_default()
