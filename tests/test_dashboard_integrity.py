"""
Tests for TraderAI Dashboard and Configuration Integrity.
Ensures app.py, config.py, and core environment bridges compile and load without errors.
"""
import ast
import os
import sys
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def test_config_loads_properly():
    """Verify config.py contains required trading profiles and universe definitions."""
    import config
    assert hasattr(config, "ALLOCATION_PROFILES"), "Missing ALLOCATION_PROFILES in config"
    assert "apex_2slot" in config.ALLOCATION_PROFILES, "Missing apex_2slot profile"
    assert "apex_3slot" in config.ALLOCATION_PROFILES, "Missing apex_3slot profile"
    assert hasattr(config, "HIGH_BETA_APEX_STOCKS"), "Missing HIGH_BETA_APEX_STOCKS"
    assert len(config.HIGH_BETA_APEX_STOCKS) >= 20, "Apex stock universe too small"
    assert config.MONTHLY_STOCK_BUDGET > 0, "Stock budget must be positive"


def test_app_syntax_compiles():
    """Verify app.py syntax is 100% valid Python AST before Streamlit attempts to run it."""
    app_path = os.path.join(ROOT, "app.py")
    assert os.path.exists(app_path), "app.py does not exist"
    
    with open(app_path, "r", encoding="utf-8") as f:
        code = f.read()
    
    # ast.parse will raise SyntaxError if anything is invalid
    parsed = ast.parse(code, filename="app.py")
    assert parsed is not None, "Failed to parse app.py AST"


def test_market_calendar_status():
    """Verify market calendar reports valid status dict with expected keys."""
    from data.market_calendar import get_market_status
    status = get_market_status()
    assert isinstance(status, dict)
    assert "is_open" in status
    assert "badge" in status
    assert "detail" in status


def test_broker_configuration_check():
    """Verify broker configuration detection does not crash without credentials."""
    from data.broker import is_configured
    configured = is_configured()
    assert isinstance(configured, bool)


def test_dashboard_has_core4_tournament_tracks():
    """Verify app.py references all Core 4 verified tracks (17 EX1, 18 R12, 19 ML G4, 20 ML C1T)."""
    app_path = os.path.join(ROOT, "app.py")
    with open(app_path, "r", encoding="utf-8") as f:
        code = f.read()

    for var in ("t17", "t18", "t19", "t20"):
        assert var in code, f"Track variable {var} not referenced in app.py"
    assert "Track 17: Phase 7 EX1" in code
    assert "Track 18: Phase 7 R12" in code
    assert "Track 19: ML Bag5 G4" in code
    assert "Track 20: ML Bag5 C1T" in code
    assert "dna_candidates" in code
    assert "sync_from_kotak" in code
    assert "remove_holding" in code
    assert code.count('http-equiv="refresh"') == 1


def test_tournament_summary_exposes_core4_and_effective_capital():
    """Verify compute_dual_summary exposes track_17..20, max_slots, and effective_capital."""
    from engine.dual_tracker import compute_dual_summary

    summary = compute_dual_summary()
    for alias in ("track_17", "track_18", "track_19", "track_20"):
        assert alias in summary
        assert isinstance(summary[alias], dict)
        assert summary[alias].get("name")
        assert "max_slots" in summary[alias]
        assert "effective_capital" in summary[alias]


def test_streamlit_apptest_renders_cleanly_without_exceptions():
    """Execute app.py end-to-end via Streamlit AppTest against cached data."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=20)
    at.run()
    assert not at.exception, f"Streamlit AppTest raised exceptions: {at.exception}"



