"""Smoke test: alle Phase-0-Module muessen importierbar sein.

Kein Verhalten wird getestet (es gibt noch keine Implementierung) —
dieser Test stellt nur sicher, dass die Paketstruktur, Docstring-Stubs
und Dependencies (pydantic, pandas, xgboost, lightgbm) korrekt
installiert und fehlerfrei importierbar sind, damit CI ab Commit 1
gruen ist.
"""

import importlib

MODULES = [
    "orchestrator.manager",
    "orchestrator.task_queue",
    "orchestrator.decision_mailer",
    "workers.data_pipeline",
    "workers.feature_engineering",
    "workers.model_training",
    "workers.backtest_runner",
    "workers.llm_trader",
    "core.portfolio",
    "core.broker_sim",
    "core.models.domain",
    "config.settings",
]


def test_all_phase0_modules_import_cleanly():
    for module_name in MODULES:
        importlib.import_module(module_name)


def test_core_dependencies_are_available():
    import lightgbm  # noqa: F401
    import pandas  # noqa: F401
    import pydantic  # noqa: F401
    import xgboost  # noqa: F401
