"""Domänenmodelle (pydantic) — geteilt zwischen core/ und workers/.

Contract:
    Dieses Modul wird die zentralen pydantic-Modelle enthalten, die
    von mehreren Workern und core/-Modulen gemeinsam genutzt werden,
    z. B. `Order`, `Fill`, `Position`, `Signal`. Damit vermeiden wir
    Schema-Drift zwischen Workern, die dieselben Konzepte referenzieren
    (z. B. `backtest_runner` und `llm_trader` referenzieren beide
    `Signal`).

Nicht Teil von Phase 0: konkrete Modelldefinitionen. Werden eingefuehrt,
sobald der erste Worker/core-Modul sie tatsaechlich braucht (Phase 1+),
um verfruehte Abstraktion zu vermeiden.
"""
