"""Tests for lean Core 4 tournament roster (Tracks 17 EX1, 18 R12, 19 ML G4, 20 ML C1T Thrust)."""
from __future__ import annotations

from engine.execution.tournament_service import TournamentService
from engine.strategies.registry import default_registry


def test_core4_registry_and_slot_capacities():
    all_strats = default_registry.all()
    assert len(all_strats) == 4
    keys = [s.key for s in all_strats]
    assert keys == [
        "phase7_ex1_3slot",
        "phase7_2slot_r12",
        "ml_b40_m40_e20_3slot",
        "ml_b40_m40_thrust_3slot",
    ]
    for s in all_strats:
        assert s.is_silent is True

    svc = TournamentService(default_registry)
    svc.initialize_default()
    assert svc.accounts["phase7_ex1_3slot"].max_slots == 3
    assert svc.accounts["phase7_2slot_r12"].max_slots == 2
    assert svc.accounts["ml_b40_m40_e20_3slot"].max_slots == 3
    assert svc.accounts["ml_b40_m40_thrust_3slot"].max_slots == 3

    summary = svc.compute_summary()
    for alias in ("track_17", "track_18", "track_19", "track_20"):
        assert alias in summary
