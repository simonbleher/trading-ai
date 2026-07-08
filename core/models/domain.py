"""Domänenmodelle (pydantic) — geteilt zwischen core/ und workers/.

Contract:
    Zentrale pydantic-Modelle, die von core/-Modulen und spaeteren
    Workern gemeinsam genutzt werden (z. B. core.broker_sim und ein
    spaeterer llm_trader-Worker referenzieren beide `Order`/`Fill`).
    Damit vermeiden wir Schema-Drift zwischen Modulen, die dieselben
    Konzepte referenzieren.

    Phase 1 fuehrt nur die Modelle ein, die core.portfolio und
    core.broker_sim tatsaechlich brauchen: `Order`, `Fill`,
    `OrderRejection`, `Position`. `Signal` (fuer model_training /
    backtest_runner) kommt erst, wenn der erste Worker es braucht.
"""

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field, field_validator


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
