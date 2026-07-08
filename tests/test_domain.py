"""Validierungsregeln der Domänenmodelle aus core.models.domain."""

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from core.models.domain import Order, Side

NOW = datetime(2026, 7, 8, tzinfo=timezone.utc)


def test_order_quantity_must_be_positive():
    with pytest.raises(ValidationError):
        Order(symbol="AAPL", side=Side.BUY, quantity=0, timestamp=NOW)

    with pytest.raises(ValidationError):
        Order(symbol="AAPL", side=Side.BUY, quantity=-5, timestamp=NOW)


def test_order_symbol_must_be_uppercase():
    with pytest.raises(ValidationError):
        Order(symbol="aapl", side=Side.BUY, quantity=1, timestamp=NOW)


def test_order_accepts_valid_payload():
    order = Order(symbol="AAPL", side=Side.BUY, quantity=10, timestamp=NOW)
    assert order.symbol == "AAPL"
    assert order.quantity == 10
