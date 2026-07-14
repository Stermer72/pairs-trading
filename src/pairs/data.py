import pandas as pd
from pathlib import Path


class DataHandler:
    """
    Downloads and serves daily closing prices for multiple tickers, one day at a time.

    At each step you get today's prices for all tickers plus the full history of
    every past day. Prices from future days are never visible, the same
    point-in-time guarantee as my backtesting engine, extended to multiple symbols.

    Tickers are aligned to a common calendar: only days where every ticker has
    a price are included. This keeps the feed consistent across all symbols.
    """

    def __init__(self, tickers: list[str], start: str, end: str, data_dir: str = "data"):
        self.tickers = tickers
        self.start = start
        self.end = end
        self.data_dir = Path(data_dir)
        self.prices: pd.DataFrame = pd.DataFrame()  # rows=dates, cols=tickers

    def load(self) -> None:
        """
        Loads closing prices for all tickers into self.prices.

        Tries to read from a local CSV first (data/prices.csv) to avoid
        hitting yfinance on every run. If the file doesn't exist, downloads
        from yfinance and saves it.
        """
        cache_path = self.data_dir / "prices.csv"

        cached = None
        if cache_path.exists():
            cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            # A cache written for a different universe cannot serve this request;
            # fall through to a fresh download in that case.
            if not set(self.tickers).issubset(cached.columns):
                cached = None

        if cached is not None:
            df = cached
        else:
            # Yahoo Finance chart API with browser impersonation via curl_cffi.
            # This bypasses both the SSL cert issue on Python 3.14/Windows and
            # the crumb-based rate limit that blocks yfinance's normal flow.
            import warnings
            from datetime import datetime
            from curl_cffi import requests as cfr

            warnings.filterwarnings("ignore")
            session = cfr.Session(impersonate="chrome110", verify=False)

            # Visit homepage to seed the session cookies, then fetch crumb
            session.get("https://finance.yahoo.com/")
            crumb = session.get(
                "https://query2.finance.yahoo.com/v1/test/getcrumb"
            ).text.strip()

            period1 = int(datetime.strptime(self.start, "%Y-%m-%d").timestamp())
            period2 = int(datetime.strptime(self.end,   "%Y-%m-%d").timestamp())

            frames = {}
            for ticker in self.tickers:
                url = (
                    f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
                    f"?interval=1d&period1={period1}&period2={period2}&crumb={crumb}"
                )
                r = session.get(url)
                result = r.json()["chart"]["result"][0]
                timestamps = result["timestamp"]
                closes = result["indicators"]["adjclose"][0]["adjclose"]
                dates = pd.to_datetime(timestamps, unit="s").normalize()
                frames[ticker] = pd.Series(closes, index=dates, name=ticker)

            df = pd.DataFrame(frames) if frames else pd.DataFrame()
            self.data_dir.mkdir(parents=True, exist_ok=True)
            df.to_csv(cache_path)

        # Keep only the requested tickers and drop any day where any ticker is missing.
        df = df[self.tickers].dropna()
        df.index = pd.to_datetime(df.index)
        df.sort_index(inplace=True)
        self.prices = df

    def __iter__(self):
        """
        Yields (timestamp, history) one day at a time in chronological order.

        - timestamp: the current date (a pandas Timestamp)
        - history: a DataFrame of all prices UP TO AND INCLUDING today.
                   history.iloc[-1] is today; history.iloc[-2] is yesterday, etc.

        The strategy should only ever read from history, never from anything
        outside this iterator, to guarantee point-in-time correctness.
        """
        if self.prices.empty:
            raise RuntimeError("Call load() before iterating.")

        for i in range(len(self.prices)):
            timestamp = self.prices.index[i]
            history = self.prices.iloc[: i + 1]  # rows 0..i inclusive, never i+1 onward
            yield timestamp, history


def train_test_split(
    prices: pd.DataFrame, train_ratio: float = 0.6
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits a price DataFrame into non-overlapping training and test periods.

    The training period is the first `train_ratio` fraction of dates;
    the test period is the remaining dates. They never overlap, the last
    training date is strictly before the first test date.

    This is the structural guarantee that prevents in-sample bias:
    beta and pair selection use only training data; the backtest runs only
    on test data that was invisible during estimation.
    """
    split_idx = int(len(prices) * train_ratio)
    train = prices.iloc[:split_idx]
    test = prices.iloc[split_idx:]
    return train, test
