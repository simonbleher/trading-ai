"""Portfolio — Zustand des simulierten Paper-Depots.

Contract:
    Haelt Cash-Bestand, offene Positionen und historische Fills. Wird
    ausschliesslich von `core.broker_sim` mutiert (via `apply_fill`) —
    kein Worker und kein anderes core-Modul schreibt direkt hierher.

    Invariante: Cash + Marktwert aller Positionen ergibt jederzeit einen
    nachvollziehbaren Gesamtwert (`equity()`); es gibt keinen Pfad, der
    Cash oder Positionen ausserhalb von `apply_fill` veraendert.

    Phase 1 unterstuetzt nur Long-Positionen (siehe
    `core.models.domain.Position`). Der Marktwert offener Positionen
    wird zwischen Fills anhand des zuletzt bekannten Fill-Preises je
    Symbol approximiert — eine echte Marktdaten-Anbindung fuer laufendes
    Mark-to-Market kommt erst mit `data_pipeline` in einer spaeteren
    Phase.
"""

from datetime import datetime

from pydantic import BaseModel

from core.models.domain import Fill, Position, Side

_ZERO_QUANTITY_EPSILON = 1e-9


class EquitySnapshot(BaseModel):
    """Zustand des Portfolios unmittelbar nach einem Fill."""

    timestamp: datetime
    cash: float
    market_value: float
    equity: float
    realized_pnl: float
    unrealized_pnl: float


class Portfolio:
    """Cash, offene Positionen, Fill-Historie und Equity-Curve eines
    simulierten Paper-Depots."""

    def __init__(self, initial_cash: float) -> None:
        if initial_cash < 0:
            raise ValueError("initial_cash must be >= 0")
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.positions: dict[str, Position] = {}
        self.fills: list[Fill] = []
        self.realized_pnl: float = 0.0
        self.equity_curve: list[EquitySnapshot] = []
        self._last_prices: dict[str, float] = {}

    def position_quantity(self, symbol: str) -> float:
        """Aktuell gehaltene Menge in `symbol`, 0.0 wenn keine Position."""
        position = self.positions.get(symbol)
        return position.quantity if position else 0.0

    def apply_fill(self, fill: Fill) -> EquitySnapshot:
        """Einzige Mutationsstelle des Portfolios. Wird ausschliesslich
        von core.broker_sim nach erfolgreicher Order-Validierung
        aufgerufen. Aktualisiert Cash/Position, haengt den Fill an die
        Historie und einen Equity-Snapshot an die Equity-Curve an."""
        if fill.side is Side.BUY:
            self._apply_buy(fill)
        else:
            self._apply_sell(fill)

        self._last_prices[fill.symbol] = fill.price
        self.fills.append(fill)

        snapshot = EquitySnapshot(
            timestamp=fill.timestamp,
            cash=self.cash,
            market_value=self.market_value(),
            equity=self.equity(),
            realized_pnl=self.realized_pnl,
            unrealized_pnl=self.unrealized_pnl(),
        )
        self.equity_curve.append(snapshot)
        return snapshot

    def _apply_buy(self, fill: Fill) -> None:
        total_cost = fill.notional + fill.commission
        self.cash -= total_cost

        existing = self.positions.get(fill.symbol)
        existing_quantity = existing.quantity if existing else 0.0
        existing_cost_basis = existing_quantity * existing.avg_price if existing else 0.0

        new_quantity = existing_quantity + fill.quantity
        new_cost_basis = existing_cost_basis + fill.notional + fill.commission
        new_avg_price = new_cost_basis / new_quantity

        self.positions[fill.symbol] = Position(
            symbol=fill.symbol, quantity=new_quantity, avg_price=new_avg_price
        )

    def _apply_sell(self, fill: Fill) -> None:
        position = self.positions[fill.symbol]
        proceeds = fill.notional - fill.commission
        self.cash += proceeds

        realized = (fill.price - position.avg_price) * fill.quantity - fill.commission
        self.realized_pnl += realized

        remaining_quantity = position.quantity - fill.quantity
        if remaining_quantity <= _ZERO_QUANTITY_EPSILON:
            del self.positions[fill.symbol]
        else:
            self.positions[fill.symbol] = Position(
                symbol=fill.symbol, quantity=remaining_quantity, avg_price=position.avg_price
            )

    def market_value(self) -> float:
        """Summe aus Menge * letztem bekannten Fill-Preis je offener
        Position. Fuer Symbole ohne bekannten Fill-Preis (sollte nicht
        vorkommen, da jede Position aus einem Fill entsteht) wird auf
        avg_price zurueckgefallen."""
        return sum(
            position.quantity * self._last_prices.get(symbol, position.avg_price)
            for symbol, position in self.positions.items()
        )

    def unrealized_pnl(self) -> float:
        return sum(
            (self._last_prices.get(symbol, position.avg_price) - position.avg_price)
            * position.quantity
            for symbol, position in self.positions.items()
        )

    def equity(self) -> float:
        return self.cash + self.market_value()
