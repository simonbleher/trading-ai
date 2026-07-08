"""Worker: data_pipeline.

Contract (siehe docs/agents/worker-contract.md):
    Input-Schema (pydantic, spaeter): Symbole, Zeitraum, Datenquelle.
    Output-Schema (pydantic, spaeter): Pfad/Referenz auf geladene,
        validierte Marktdaten + Metadaten (Zeilenanzahl, Zeitraum,
        Luecken-Check).
    Validierung: keine fehlenden Pflichtspalten (OHLCV), keine
        Duplikate im Zeitindex, Zeitraum liegt nicht in der Zukunft.

    Aufgabe: Rohdaten (Marktdaten) laden und in ein validiertes,
    konsistentes Format bringen. Nur lesender Zugriff auf externe
    Datenquellen — kein Order-Ausfuehrungspfad (siehe ADR-0002).

Nicht Teil von Phase 0: konkrete Datenquelle/Implementierung.
"""


def run(payload):
    """Stateless Entry Point: validierter Input -> validierter Output."""
    raise NotImplementedError
