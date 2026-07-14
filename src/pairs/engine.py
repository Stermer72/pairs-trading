import pandas as pd
from src.pairs.execution import Order, ExecutionHandler


class Engine:
    """
    Two-leg event loop: iterates the data feed bar by bar, asks the strategy for a
    signal, converts it into two orders (one per leg), executes them with costs,
    and updates the portfolio.

    Signal -> orders:
        +1 (long spread)  -> buy  quantity  shares of A, sell round(beta*quantity) shares of B
        -1 (short spread) -> sell quantity  shares of A, buy  round(beta*quantity) shares of B
         0 (flat)         -> close any open position in both legs

    Costs (commission + slippage) are applied to BOTH legs on every trade.
    """

    def __init__(
        self,
        handler,
        strategy,
        portfolio,
        execution: ExecutionHandler,
        ticker_a: str,
        ticker_b: str,
        beta: float,
        quantity: int = 100,
    ):
        self.handler = handler
        self.strategy = strategy
        self.portfolio = portfolio
        self.execution = execution
        self.ticker_a = ticker_a
        self.ticker_b = ticker_b
        self.beta = beta
        self.quantity = quantity

    def run(self) -> None:
        for timestamp, history in self.handler:
            price_a = float(history[self.ticker_a].iloc[-1])
            price_b = float(history[self.ticker_b].iloc[-1])

            signal = self.strategy.on_bar(timestamp, history)

            # Translate signal into target share counts for each leg.
            # Use strategy.current_beta so Kalman strategies get the live beta;
            # fixed-beta strategies expose their constant via the same property.
            beta = self.strategy.current_beta
            if signal == 1:
                target_a = +self.quantity
                target_b = -round(beta * self.quantity)
            elif signal == -1:
                target_a = -self.quantity
                target_b = +round(beta * self.quantity)
            else:
                target_a = 0
                target_b = 0

            # How many shares do we still need to buy/sell to reach the target?
            order_qty_a = target_a - self.portfolio.pos_a
            order_qty_b = target_b - self.portfolio.pos_b

            fill_a = None
            fill_b = None

            if order_qty_a != 0:
                fill_a = self.execution.execute(
                    Order(timestamp=timestamp, quantity=order_qty_a),
                    pd.Series({"Close": price_a}),
                )
            if order_qty_b != 0:
                fill_b = self.execution.execute(
                    Order(timestamp=timestamp, quantity=order_qty_b),
                    pd.Series({"Close": price_b}),
                )

            self.portfolio.update(fill_a, fill_b, price_a, price_b, timestamp)
