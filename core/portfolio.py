"""Portfolio — Zustand des simulierten Paper-Depots.

Contract:
    Haelt Cash-Bestand, offene Positionen und historische Fills. Wird
    ausschliesslich von `core.broker_sim` mutiert — kein Worker
    schreibt direkt in das Portfolio.

    Erwartete Datenmodelle (pydantic, spaeter, in `core/models/`):
    `Position` (symbol, quantity, avg_price), `Fill` (symbol, quantity,
    price, timestamp, side).

    Invariante: Cash + Marktwert aller Positionen ergibt jederzeit
    einen nachvollziehbaren Gesamtwert; es gibt keinen Pfad, der Cash
    oder Positionen ausserhalb von `core.broker_sim`-Fills veraendert.

Nicht Teil von Phase 0: konkrete Implementierung. Kommt mit Phase 1
(Paper-Broker-Engine).
"""
