import pandas as pd


class Portfolio:
    """
    Tracks two simultaneous positions and computes equity at each bar.

    equity = cash + pos_a * price_a + pos_b * price_b

    For a pairs trade, pos_a and pos_b move in opposite directions:
    a long-spread position has positive pos_a and negative pos_b (or vice versa).
    The equity formula naturally handles both legs at once.
    """

    def __init__(self, initial_cash: float = 100_000.0):
        self.cash = initial_cash
        self.pos_a = 0.0
        self.pos_b = 0.0
        self._history: list[dict] = []

    def update(self, fill_a, fill_b, price_a: float, price_b: float, timestamp) -> None:
        """
        Applies fills for both legs (either may be None if no trade occurred),
        then records equity, cash, and positions for this bar.
        """
        if fill_a is not None:
            self.cash -= fill_a.quantity * fill_a.price + fill_a.commission
            self.pos_a += fill_a.quantity
        if fill_b is not None:
            self.cash -= fill_b.quantity * fill_b.price + fill_b.commission
            self.pos_b += fill_b.quantity

        equity = self.cash + self.pos_a * price_a + self.pos_b * price_b
        self._history.append({
            "timestamp": timestamp,
            "equity": equity,
            "cash": self.cash,
            "pos_a": self.pos_a,
            "pos_b": self.pos_b,
        })

    def get_equity_curve(self) -> pd.Series:
        return self.get_history()["equity"]

    def get_history(self) -> pd.DataFrame:
        return pd.DataFrame(self._history).set_index("timestamp")
