"""Broker-Simulator — einzige Order-Ausfuehrungsstelle im gesamten Repo.

Contract:
    Dies ist gemaess ADR-0002 die EINZIGE Stelle im Code, die
    Paper-Orders "ausfuehrt" (Fills gegen `core.portfolio` erzeugt).
    Es gibt keinen zweiten Ausfuehrungspfad und keine Verbindung zu
    einem echten Broker.

    Input-Schema (pydantic, spaeter): Order (symbol, side, quantity,
        order_type, timestamp).
    Output-Schema (pydantic, spaeter): Fill oder Rejection-Grund
        (z. B. "insufficient_cash"), immer mit aktualisiertem
        Portfolio-Snapshot.
    Validierung: keine Order ohne ausreichende Deckung (Cash bzw.
        Position fuer Verkauf), keine negative Quantity.

    TRADING_MODE ist strukturell immer "paper" (siehe ADR-0002) — es
    gibt keinen "live"-Codepfad, der aktiviert werden koennte.

Nicht Teil von Phase 0: konkrete Fill-/Slippage-Logik. Kommt mit
Phase 1 (Paper-Broker-Engine).
"""
