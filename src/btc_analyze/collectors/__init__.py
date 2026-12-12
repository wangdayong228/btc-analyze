"""All collectors, in default run order."""

from btc_analyze.collectors.base import Collector
from btc_analyze.collectors.bgeometrics import BGeometrics
from btc_analyze.collectors.binance import BinanceFutures, BinanceSpot
from btc_analyze.collectors.coinbase import Coinbase
from btc_analyze.collectors.coinmetrics import CoinMetrics
from btc_analyze.collectors.deribit import DeribitDvol
from btc_analyze.collectors.looknode import LookNodeCsv
from btc_analyze.collectors.public import DefiLlamaStablecoins, FearGreed, Fred, Mempool

ALL: list[Collector] = [
    BinanceSpot(),
    BinanceFutures(),
    Coinbase(),
    DeribitDvol(),
    CoinMetrics(),
    BGeometrics(),
    Mempool(),
    FearGreed(),
    DefiLlamaStablecoins(),
    Fred(),
    LookNodeCsv(),
]

REGISTRY: dict[str, Collector] = {c.name: c for c in ALL}
