from dataclasses import dataclass

import pandas as pd


@dataclass
class Order:
    timestamp: object
    quantity: float   # positive = buy, negative = sell


@dataclass
class Fill:
    timestamp: object
    quantity: float   # positive = buy, negative = sell
    price: float
    commission: float = 0.0


class ExecutionHandler:
    """Converts orders into fills, applying slippage and a flat commission per trade."""

    def __init__(self, commission: float = 0.0, slippage: float = 0.0):
        self.commission = commission  # flat fee deducted per trade
        self.slippage = slippage      # fraction of close price lost on each side

    def execute(self, order: Order, bar: pd.Series) -> Fill:
        close = bar["Close"]
        if order.quantity > 0:
            fill_price = close * (1 + self.slippage)
        else:
            fill_price = close * (1 - self.slippage)
        return Fill(
            timestamp=order.timestamp,
            quantity=order.quantity,
            price=fill_price,
            commission=self.commission,
        )
