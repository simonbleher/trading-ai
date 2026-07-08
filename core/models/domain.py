"""Domänenmodelle (pydantic) — geteilt zwischen core/ und workers/.

Contract:
    Zentrale pydantic-Modelle, die von core/-Modulen und spaeteren
    Workern gemeinsam genutzt werden (z. B. core.broker_sim und ein
    spaeterer llm_trader-Worker referenzieren beide `Order`/`Fill`).
    Damit vermeiden wir Schema-Drift zwischen Modulen, die dieselben
    Konzepte referenzieren.

    Phase 1 fuehrte die Modelle ein, die core.portfolio und
    core.broker_sim brauchen: `Order`, `Fill`, `OrderRejection`,
    `Position`. Phase 2 (workers/data_pipeline.py) ergaenzt `MarketBar`
    und `DataGap` fuer validierte OHLCV-Zeitreihen. Phase 3
    (workers/feature_engineering.py) ergaenzt `FeatureRow` -- geteilt
    mit Phase 4 (workers/model_training.py), das `features` als `X`
    und `label` als `y` konsumiert. Phase 5 (workers/backtest_runner.py)
    ergaenzt `Signal` -- die walk-forward Out-of-sample-Vorhersagen aus
    `workers.model_training.ModelTrainingOutput.oos_signals`, die
    `backtest_runner` in echte Orders gegen `core.broker_sim` uebersetzt
    (siehe ADR-0007).
"""

import math
from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class Side(str, Enum):
    """Order-/Fill-Richtung."""

    BUY = "buy"
    SELL = "sell"


class OrderType(str, Enum):
    """Unterstuetzte Order-Typen. Phase 1: nur Market-Orders."""

    MARKET = "market"


class Order(BaseModel):
    """Ein Order-Auftrag an core.broker_sim."""

    symbol: str
    side: Side
    quantity: float = Field(gt=0)
    order_type: OrderType = OrderType.MARKET
    timestamp: datetime

    @field_validator("symbol")
    @classmethod
    def symbol_must_be_uppercase(cls, v: str) -> str:
        if v != v.upper():
            raise ValueError("symbol must be uppercase")
        return v


class Fill(BaseModel):
    """Eine ausgefuehrte Order, inklusive Slippage und Kommission.

    `price` ist der tatsaechliche Fill-Preis nach Slippage, nicht der
    urspruengliche Marktpreis.
    """

    symbol: str
    side: Side
    quantity: float = Field(gt=0)
    price: float = Field(gt=0)
    commission: float = Field(ge=0)
    timestamp: datetime

    @property
    def notional(self) -> float:
        """Bruttowert des Fills (quantity * price), ohne Kommission."""
        return self.quantity * self.price


class OrderRejection(BaseModel):
    """Grund, warum core.broker_sim eine Order nicht ausgefuehrt hat."""

    symbol: str
    reason: str
    timestamp: datetime


class Position(BaseModel):
    """Offene Position in einem Symbol.

    Phase 1 unterstuetzt nur Long-Positionen: quantity ist immer >= 0,
    ein Sell ist nur gegen eine bestehende Long-Position gedeckt (siehe
    core.broker_sim). Leerverkauf ist bewusst nicht Teil von Phase 1.
    """

    symbol: str
    quantity: float = Field(ge=0, default=0.0)
    avg_price: float = Field(ge=0, default=0.0)


class MarketBar(BaseModel):
    """Ein OHLCV-Balken fuer ein Symbol/Intervall, erzeugt von
    workers.data_pipeline.

    `is_gap=True` markiert einen Balken, fuer den keine verlaesslichen
    OHLCV-Werte vorliegen (z. B. eine NaN-Zeile aus der Datenquelle).
    In diesem Fall sind alle OHLCV-Felder `None` — es werden NIE Werte
    erfunden, um eine Luecke zu fuellen (siehe ADR-0004). Ein
    Nicht-Luecken-Balken (`is_gap=False`) muss dagegen vollstaendige,
    plausible OHLCV-Werte tragen. Diese Zweiteilung wird strukturell
    per model_validator erzwungen, nicht nur per Konvention.
    """

    symbol: str
    timestamp: datetime
    open: float | None = Field(default=None, gt=0)
    high: float | None = Field(default=None, gt=0)
    low: float | None = Field(default=None, gt=0)
    close: float | None = Field(default=None, gt=0)
    volume: float | None = Field(default=None, ge=0)
    is_gap: bool = False

    @field_validator("symbol")
    @classmethod
    def symbol_must_be_uppercase(cls, v: str) -> str:
        if v != v.upper():
            raise ValueError("symbol must be uppercase")
        return v

    @field_validator("timestamp")
    @classmethod
    def timestamp_must_be_tz_aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("timestamp must be timezone-aware (UTC)")
        if v > datetime.now(timezone.utc):
            raise ValueError("timestamp must not be in the future")
        return v

    @model_validator(mode="after")
    def ohlcv_consistency(self) -> "MarketBar":
        fields = (self.open, self.high, self.low, self.close, self.volume)
        if self.is_gap:
            if any(f is not None for f in fields):
                raise ValueError("gap bar (is_gap=True) must not carry OHLCV values")
            return self

        if any(f is None for f in fields):
            raise ValueError("non-gap bar (is_gap=False) requires all OHLCV values")
        if self.high < self.low:
            raise ValueError("high must be >= low")
        return self


class DataGap(BaseModel):
    """Erkannter zeitlicher Sprung zwischen zwei aufeinanderfolgenden
    echten Balken eines Symbols (Differenz > 1 Intervall).

    Grobe, kalender-unbewusste Schaetzung (siehe ADR-0004) — unterscheidet
    nicht zwischen regulaerem Marktschluss (Wochenende, Feiertag) und
    einem tatsaechlichen Datenqualitaetsproblem. Dient ausschliesslich
    dazu, Luecken sichtbar statt still zu machen.
    """

    symbol: str
    after: datetime
    before: datetime
    missing_intervals: int = Field(ge=1)

    @model_validator(mode="after")
    def before_after_ordered(self) -> "DataGap":
        if self.before <= self.after:
            raise ValueError("before must be after 'after'")
        return self


class FeatureRow(BaseModel):
    """Ein Feature-Vektor + Label fuer einen einzelnen Zeitpunkt,
    erzeugt von workers.feature_engineering und konsumiert von
    workers.model_training (siehe ADR-0005).

    `features` und `label`/`forward_return` sind strukturell getrennte
    Felder -- es gibt keinen Weg, das Label versehentlich als Feature
    zu benutzen, ausser durch aktives Umschreiben dieses Schemas.
    `label=None` bedeutet: dieser Punkt ist von Training/Evaluation
    ausgeschlossen (neutrale Zone oder kein Forward-Preis verfuegbar
    -- siehe ADR-0005), nicht "unbekannter Wert, der geschaetzt werden
    muss".
    """

    symbol: str
    timestamp: datetime
    features: dict[str, float]
    label: int | None = Field(default=None)
    forward_return: float | None = Field(default=None)

    @field_validator("symbol")
    @classmethod
    def symbol_must_be_uppercase(cls, v: str) -> str:
        if v != v.upper():
            raise ValueError("symbol must be uppercase")
        return v

    @field_validator("label")
    @classmethod
    def label_must_be_binary_or_none(cls, v: int | None) -> int | None:
        if v is not None and v not in (0, 1):
            raise ValueError("label must be 0, 1, or None")
        return v

    @field_validator("features")
    @classmethod
    def features_must_not_be_empty_and_finite(cls, v: dict[str, float]) -> dict[str, float]:
        if not v:
            raise ValueError("features must not be empty")
        for name, value in v.items():
            if not math.isfinite(value):
                raise ValueError(f"feature {name!r} must be finite, got {value}")
        return v

    @field_validator("forward_return")
    @classmethod
    def forward_return_must_be_finite(cls, v: float | None) -> float | None:
        if v is not None and not math.isfinite(v):
            raise ValueError(f"forward_return must be finite, got {v}")
        return v

    @model_validator(mode="after")
    def label_requires_forward_return(self) -> "FeatureRow":
        if self.label is not None and self.forward_return is None:
            raise ValueError("a non-null label requires a non-null forward_return")
        return self


class Signal(BaseModel):
    """Eine walk-forward Out-of-sample-Vorhersage fuer einen Zeitpunkt,
    erzeugt von workers.model_training (`ModelTrainingOutput.oos_signals`)
    und konsumiert von workers.backtest_runner (siehe ADR-0007).

    `prediction` ist dieselbe Long-only-Semantik wie `FeatureRow.label`
    (ADR-0005/0006): `1` = Long-Signal, `0` = Cash halten, nie ein
    simuliertes Short.
    """

    symbol: str
    timestamp: datetime
    prediction: Literal[0, 1]

    @field_validator("symbol")
    @classmethod
    def symbol_must_be_uppercase(cls, v: str) -> str:
        if v != v.upper():
            raise ValueError("symbol must be uppercase")
        return v
