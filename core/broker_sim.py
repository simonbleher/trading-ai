"""Broker-Simulator — einzige Order-Ausfuehrungsstelle im gesamten Repo.

Contract:
    Dies ist gemaess ADR-0002 die EINZIGE Stelle im Code, die
    Paper-Orders "ausfuehrt" (Fills gegen `core.portfolio` erzeugt).
    Es gibt keinen zweiten Ausfuehrungspfad und keine Verbindung zu
    einem echten Broker.

    Input: `core.models.domain.Order` + ein vom Aufrufer uebergebener
        `market_price` (Phase 1 hat keine Marktdaten-Anbindung — die
        kommt erst mit `data_pipeline`).
    Output: `Fill` bei erfolgreicher Ausfuehrung, sonst
        `OrderRejection` mit Grund (z. B. "insufficient_cash",
        "insufficient_position"). Nie eine stille Teilausfuehrung.
    Validierung: keine Order ohne ausreichende Deckung (Cash fuer Kauf
        bzw. bestehende Long-Position fuer Verkauf — Leerverkauf ist
        nicht Teil von Phase 1). `Order.quantity` > 0 ist bereits durch
        das pydantic-Schema erzwungen.

    TRADING_MODE ist strukturell immer "paper" (siehe ADR-0002) — es
    gibt keinen "live"-Codepfad, der aktiviert werden koennte.

    Transaktionskosten (Slippage + Kommission) sind ueber `BrokerConfig`
    konfigurierbar, Default ist bewusst nicht kostenlos — siehe
    ADR-0003 fuer die Begruendung der Default-Werte.

    Determinismus: keine Zufallskomponente. Gleicher Input (Order,
    market_price, Portfolio-Zustand, Config) fuehrt immer zu exakt
    demselben Fill/derselben Rejection.
"""

from dataclasses import dataclass

from core.models.domain import Fill, Order, OrderRejection, Side
from core.portfolio import Portfolio

_BPS = 10_000


@dataclass(frozen=True)
class BrokerConfig:
    """Transaktionskosten-Annahmen fuer den Broker-Simulator.

    Defaults siehe ADR-0003. Bewusst nicht null: ein kostenloser
    Backtest gegen diesen Simulator wuerde spaeter systematisch zu
    optimistische Ergebnisse liefern.
    """

    commission_bps: float = 10.0
    slippage_bps: float = 5.0

    def __post_init__(self) -> None:
        if self.commission_bps < 0:
            raise ValueError("commission_bps must be >= 0")
        if self.slippage_bps < 0:
            raise ValueError("slippage_bps must be >= 0")


class BrokerSim:
    """Fuehrt Orders deterministisch gegen ein `core.portfolio.Portfolio`
    aus. Einzige Order-Ausfuehrungsstelle im Repo (ADR-0002)."""

    def __init__(self, portfolio: Portfolio, config: BrokerConfig | None = None) -> None:
        self.portfolio = portfolio
        self.config = config or BrokerConfig()

    def execute(self, order: Order, market_price: float) -> Fill | OrderRejection:
        """Validiert und fuellt `order` zum uebergebenen `market_price`.

        Bei erfolgreicher Ausfuehrung wird `self.portfolio` via
        `Portfolio.apply_fill` mutiert und der `Fill` zurueckgegeben.
        Schlaegt die Deckungspruefung fehl, bleibt das Portfolio
        unveraendert und eine `OrderRejection` wird zurueckgegeben.
        """
        if market_price <= 0:
            raise ValueError("market_price must be > 0")

        fill_price = self._fill_price(order.side, market_price)
        notional = order.quantity * fill_price
        commission = notional * (self.config.commission_bps / _BPS)

        if order.side is Side.BUY:
            total_cost = notional + commission
            if total_cost > self.portfolio.cash:
                return OrderRejection(
                    symbol=order.symbol,
                    reason="insufficient_cash",
                    timestamp=order.timestamp,
                )
        else:
            held = self.portfolio.position_quantity(order.symbol)
            if order.quantity > held:
                return OrderRejection(
                    symbol=order.symbol,
                    reason="insufficient_position",
                    timestamp=order.timestamp,
                )

        fill = Fill(
            symbol=order.symbol,
            side=order.side,
            quantity=order.quantity,
            price=fill_price,
            commission=commission,
            timestamp=order.timestamp,
        )
        self.portfolio.apply_fill(fill)
        return fill

    def _fill_price(self, side: Side, market_price: float) -> float:
        """Wendet Slippage nachteilig zur Order-Richtung an: Kaeufe
        fuellen teurer, Verkaeufe billiger als der Referenzpreis."""
        slippage = self.config.slippage_bps / _BPS
        if side is Side.BUY:
            return market_price * (1 + slippage)
        return market_price * (1 - slippage)
