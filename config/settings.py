"""Zentrale Konfiguration, geladen aus Umgebungsvariablen (.env).

Contract:
    Liest Werte aus der Umgebung (siehe .env.example fuer die
    vollstaendige Liste). `TRADING_MODE` ist strukturell auf "paper"
    beschraenkt (siehe ADR-0002) — es gibt keinen "live"-Wert, den
    diese Konfiguration akzeptiert.

Nicht Teil von Phase 0: konkrete Implementierung (z. B. pydantic
Settings). Kommt, sobald der erste Worker echte Config braucht.
"""
