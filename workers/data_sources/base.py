"""Adapter-Interface fuer Marktdaten-Quellen.

Contract:
    `workers/data_pipeline.py` haengt nur von diesem Interface ab, nie
    von einer konkreten Quelle (z. B. yfinance) direkt. Grund: die
    erste Implementierung (`YFinanceDataSource`) hat eine harte
    ~730-Tage-Grenze fuer 1h-Intraday-Daten. Ein spaeterer Wechsel auf
    einen bezahlten Intraday-Anbieter soll ein neuer Adapter sein,
    keine Aenderung an data_pipeline.py oder downstream Workern. Siehe
    ADR-0004.

    `fetch()` liefert ausschliesslich rohe Daten zurueck — keine
    Validierung, keine Luecken-Behandlung, keine Deduplizierung. Diese
    Aufgaben gehoeren zu `workers/data_pipeline.py`, nicht zum Adapter.
"""

from abc import ABC, abstractmethod
from datetime import datetime

import pandas as pd


class DataSourceError(Exception):
    """Eine Datenquelle konnte eine Fetch-Anfrage nicht erfuellen.

    Wird bewusst laut geworfen (z. B. bei Zeitraeumen ausserhalb der
    von der Quelle unterstuetzten Grenzen, Netzwerkfehlern) statt still
    leere/unvollstaendige Daten zurueckzugeben.
    """


class DataSource(ABC):
    """Abstrakte Basisklasse fuer Marktdaten-Adapter."""

    name: str

    @abstractmethod
    def fetch(self, symbol: str, start: datetime, end: datetime, interval: str) -> pd.DataFrame:
        """Liefert rohe OHLCV-Daten fuer `symbol` im Zeitraum [start, end).

        Rueckgabe: pandas DataFrame mit tz-aware UTC-DatetimeIndex und
        genau den Spalten `open`, `high`, `low`, `close`, `volume`
        (lowercase). Kann NaN-Werte oder Zeitluecken enthalten — das zu
        behandeln ist Aufgabe von workers.data_pipeline, nicht des
        Adapters.

        Wirft `DataSourceError`, wenn die Anfrage strukturell nicht
        erfuellbar ist (z. B. Zeitraum ausserhalb der unterstuetzten
        Grenzen der Quelle, Netzwerk-/API-Fehler beim Abruf).
        """
        raise NotImplementedError
