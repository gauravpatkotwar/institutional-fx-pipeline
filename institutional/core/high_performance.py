"""
High-Performance Compute Layer
===============================
Integrates Numba, DuckDB, ArcticDB for C-speed financial computations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
from numba import njit, prange
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import warnings
warnings.filterwarnings("ignore")

try:
    import duckdb
    HAS_DUCKDB = True
except ImportError:
    HAS_DUCKDB = False

try:
    import arcticdb as adb
    HAS_ARCTIC = True
except ImportError:
    HAS_ARCTIC = False


# =============================================================================
# Numba-Accelerated Core Functions
# =============================================================================

@njit(parallel=True, fastmath=True, cache=True)
def triple_barrier_labels_numba(
    prices: np.ndarray,
    profit_target: float,
    stop_loss: float,
    max_holding: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Numba-accelerated triple-barrier labeling (100x faster than Python).
    
    Args:
        prices: Close prices array
        profit_target: Profit target as fraction (e.g., 0.002 = 20 pips)
        stop_loss: Stop loss as fraction
        max_holding: Max holding periods
        
    Returns:
        labels: 1 (profit), -1 (stop), 0 (vertical)
        barrier_hit: 0=vertical, 1=upper, 2=lower
        holding: periods held
    """
    n = len(prices)
    labels = np.zeros(n, dtype=np.int32)
    barrier_hit = np.zeros(n, dtype=np.int32)
    holding = np.zeros(n, dtype=np.int32)
    
    for i in prange(n - max_holding):
        entry = prices[i]
        upper = entry * (1 + profit_target)
        lower = entry * (1 - stop_loss)
        
        future = prices[i+1:i+1+max_holding]
        
        upper_hits = np.where(future >= upper)[0]
        lower_hits = np.where(future <= lower)[0]
        
        first_upper = upper_hits[0] if len(upper_hits) > 0 else max_holding
        first_lower = lower_hits[0] if len(lower_hits) > 0 else max_holding
        
        if first_upper < first_lower:
            labels[i] = 1
            barrier_hit[i] = 1
            holding[i] = first_upper + 1
        elif first_lower < first_upper:
            labels[i] = -1
            barrier_hit[i] = 2
            holding[i] = first_lower + 1
        else:
            holding[i] = max_holding
            barrier_hit[i] = 0
            # Vertical barrier - label by return
            ret = (future[-1] - entry) / entry
            labels[i] = 1 if ret > 0 else -1
    
    return labels, barrier_hit, holding


@njit(parallel=True, fastmath=True, cache=True)
def fractional_diff_weights_numba(d: float, max_lag: int) -> np.ndarray:
    """Numba-accelerated fractional differentiation weights."""
    weights = np.empty(max_lag, dtype=np.float64)
    weights[0] = 1.0
    for k in range(1, max_lag):
        w = -weights[k-1] * (d - k + 1) / k
        weights[k] = w
    return weights[::-1]


@njit(parallel=True, fastmath=True, cache=True)
def fractional_diff_numba(series: np.ndarray, d: float, max_lag: int = 1000) -> np.ndarray:
    """Numba-accelerated fractional differentiation."""
    n = len(series)
    weights = fractional_diff_weights_numba(d, min(max_lag, n))
    w_len = len(weights)
    
    result = np.full(n, np.nan, dtype=np.float64)
    for i in prange(w_len - 1, n):
        window = series[i - w_len + 1:i + 1]
        if not np.any(np.isnan(window)):
            result[i] = np.dot(weights, window)
    return result


@njit(parallel=True, fastmath=True, cache=True)
def realized_volatility_numba(returns: np.ndarray, window: int) -> np.ndarray:
    """Numba-accelerated realized volatility (sum of squared returns)."""
    n = len(returns)
    rv = np.full(n, np.nan, dtype=np.float64)
    for i in prange(window, n):
        rv[i] = np.sum(returns[i-window:i] ** 2)
    return rv


@njit(parallel=True, fastmath=True, cache=True)
def bipower_variation_numba(returns: np.ndarray, window: int) -> np.ndarray:
    """Numba-accelerated bipower variation (robust to jumps)."""
    n = len(returns)
    bv = np.full(n, np.nan, dtype=np.float64)
    mu1 = np.sqrt(2 / np.pi)
    for i in prange(window + 1, n):
        abs_ret = np.abs(returns[i-window:i])
        bv[i] = (np.pi / 2) * np.sum(abs_ret[:-1] * abs_ret[1:]) / (mu1 ** 2)
    return bv


@njit(parallel=True, fastmath=True, cache=True)
def order_flow_imbalance_numba(bid_vol: np.ndarray, ask_vol: np.ndarray, window: int) -> np.ndarray:
    """Numba-accelerated OFI computation."""
    n = len(bid_vol)
    ofi = np.full(n, np.nan, dtype=np.float64)
    for i in prange(window, n):
        buy_vol = np.sum(bid_vol[i-window:i])
        sell_vol = np.sum(ask_vol[i-window:i])
        total = buy_vol + sell_vol
        if total > 0:
            ofi[i] = (buy_vol - sell_vol) / total
    return ofi


@njit(fastmath=True, cache=True)
def kyle_lambda_numba(returns: np.ndarray, signed_vol: np.ndarray, window: int) -> np.ndarray:
    """Numba-accelerated Kyle's lambda."""
    n = len(returns)
    lam = np.full(n, np.nan, dtype=np.float64)
    for i in range(window, n):
        x = signed_vol[i-window:i]
        y = returns[i-window:i]
        if np.any(np.isnan(x)) or np.any(np.isnan(y)):
            continue
        cov_xy = np.mean(x * y) - np.mean(x) * np.mean(y)
        var_x = np.var(x)
        if var_x > 0:
            lam[i] = cov_xy / var_x
    return lam


# =============================================================================
# DuckDB Analytical Queries
# =============================================================================

class DuckDBAnalytics:
    """Ultra-fast analytical queries on partitioned Parquet data."""
    
    def __init__(self, db_path: str = ":memory:"):
        if not HAS_DUCKDB:
            raise ImportError("duckdb not installed")
        self.conn = duckdb.connect(db_path)
        self.conn.execute("INSTALL parquet; LOAD parquet;")
    
    def register_parquet(self, table_name: str, path: str):
        """Register a Parquet file/folder as a DuckDB table."""
        self.conn.execute(f"CREATE VIEW {table_name} AS SELECT * FROM read_parquet('{path}')")
    
    def query(self, sql: str) -> pd.DataFrame:
        """Execute SQL and return pandas DataFrame."""
        return self.conn.execute(sql).df()
    
    def query_pl(self, sql: str) -> pl.DataFrame:
        """Execute SQL and return Polars DataFrame."""
        return pl.from_arrow(self.conn.execute(sql).arrow())
    
    def compute_pair_stats(self, symbol: str) -> pd.DataFrame:
        """Compute comprehensive statistics for a currency pair."""
        sym_clean = symbol.replace('/', '_').replace('.', '_')
        sql = f"""
        SELECT 
            symbol,
            COUNT(*) as n_bars,
            MIN(datetime) as start_date,
            MAX(datetime) as end_date,
            AVG(close) as avg_price,
            STDDEV(close) as price_std,
            AVG(volume) as avg_volume,
            AVG(spread_pips) as avg_spread_pips,
            MAX(high - low) as max_range,
            AVG(high - low) as avg_range
        FROM {sym_clean} 
        GROUP BY symbol
        """
        return self.query(sql)
    
    def compute_rolling_correlation(self, symbols: List[str], window: int = 1000) -> pd.DataFrame:
        """Compute rolling correlations between pairs."""
        # Requires prices in long format
        sym_list = ",".join([f"'{s}'" for s in symbols])
        sql = f"""
        SELECT 
            datetime,
            symbol,
            close,
            AVG(close) OVER (PARTITION BY symbol ORDER BY datetime ROWS BETWEEN {window} PRECEDING AND CURRENT ROW) as ma_close
        FROM prices
        WHERE symbol IN ({sym_list})
        """
        return self.query(sql)
    
    def detect_gaps(self, symbol: str, expected_freq: str = "1min") -> pd.DataFrame:
        """Detect gaps in time series data."""
        sym_clean = symbol.replace('/', '_').replace('.', '_')
        sql = f"""
        SELECT 
            datetime,
            LAG(datetime) OVER (ORDER BY datetime) as prev_dt,
            datetime - LAG(datetime) OVER (ORDER BY datetime) as gap
        FROM {sym_clean}
        WHERE gap > INTERVAL '{expected_freq}'
        ORDER BY gap DESC
        """
        return self.query(sql)


# =============================================================================
# ArcticDB High-Throughput Storage
# =============================================================================

@dataclass
class ArcticConfig:
    """ArcticDB configuration."""
    library: str = "fx_data"
    host: str = "lmdb:///tmp/arctic"  # or "s3://bucket/arctic"
    chunk_size: str = "D"  # Daily chunks


class ArcticStore:
    """ArcticDB wrapper for high-throughput FX data storage."""
    
    def __init__(self, config: ArcticConfig = None):
        if not HAS_ARCTIC:
            raise ImportError("arcticdb not installed")
        self.config = config or ArcticConfig()
        self.ac = adb.Arctic(self.config.host)
        
        # Create library if not exists
        if self.config.library not in self.ac.list_libraries():
            self.ac.create_library(self.config.library)
        
        self.lib = self.ac[self.config.library]
    
    def write_ticks(self, symbol: str, df: pd.DataFrame, chunk_size: str = "D"):
        """Write tick/bar data with automatic partitioning."""
        # Ensure datetime index
        if 'datetime' in df.columns:
            df = df.set_index('datetime')
        df.index = pd.to_datetime(df.index)
        
        self.lib.write(
            symbol.replace('/', '_').replace('.', '_'),
            df,
            chunk_size=chunk_size,
            overwrite=False  # Append if exists
        )
    
    def read_ticks(self, symbol: str, start: str = None, end: str = None) -> pd.DataFrame:
        """Read tick/bar data with optional date filtering."""
        sym = symbol.replace('/', '_').replace('.', '_')
        
        if sym not in self.lib.list_symbols():
            return pd.DataFrame()
        
        if start and end:
            return self.lib.read(sym, date_range=(start, end)).data
        elif start:
            return self.lib.read(sym, date_range=(start, None)).data
        else:
            return self.lib.read(sym).data
    
    def read_chunked(self, symbol: str, chunk_size: str = "100000") -> pd.DataFrame:
        """Read data in chunks for large datasets."""
        sym = symbol.replace('/', '_').replace('.', '_')
        return self.lib.read(sym, chunk_size=chunk_size).data
    
    def update_metadata(self, symbol: str, metadata: Dict):
        """Update symbol metadata."""
        sym = symbol.replace('/', '_').replace('.', '_')
        if sym in self.lib.list_symbols():
            item = self.lib.read(sym)
            item.metadata = metadata
            self.lib.update(sym, item)
    
    def list_symbols(self) -> List[str]:
        """List all stored symbols."""
        return self.lib.list_symbols()
    
    def get_symbol_info(self, symbol: str) -> Dict:
        """Get symbol metadata and info."""
        sym = symbol.replace('/', '_').replace('.', '_')
        if sym not in self.lib.list_symbols():
            return {}
        item = self.lib.read(sym)
        return {
            "symbol": symbol,
            "rows": len(item.data),
            "start": item.data.index.min(),
            "end": item.data.index.max(),
            "columns": list(item.data.columns),
            "metadata": item.metadata
        }


# =============================================================================
# Unified High-Performance Pipeline Component
# =============================================================================

class HighPerformancePipeline:
    """
    Unified interface combining Numba, DuckDB, and ArcticDB
    for per-pair high-speed processing.
    """
    
    def __init__(self, arctic_config: ArcticConfig = None, use_duckdb: bool = True):
        self.use_duckdb = use_duckdb and HAS_DUCKDB
        self.duckdb = DuckDBAnalytics() if self.use_duckdb else None
        self.arctic = ArcticStore(arctic_config) if HAS_ARCTIC else None
    
    def process_pair_fast(
        self,
        symbol: str,
        df: pd.DataFrame,
        profit_target_pips: int = 20,
        stop_loss_pips: int = 10,
        max_holding: int = 20
    ) -> Dict:
        """
        Process a single pair with Numba-accelerated functions.
        
        Returns:
            Dict with labels, features, and performance metrics
        """
        # Prepare data
        prices = df['close'].values
        pip_size = 0.01 if 'JPY' in symbol else 0.0001
        profit_target = profit_target_pips * pip_size
        stop_loss = stop_loss_pips * pip_size
        
        # Numba-accelerated labeling
        labels, barrier_hit, holding = triple_barrier_labels_numba(
            prices, profit_target, stop_loss, max_holding
        )
        
        # Numba-accelerated features
        returns = np.diff(np.log(prices))
        returns = np.concatenate([[0], returns])
        
        rv = realized_volatility_numba(returns, 100)
        bv = bipower_variation_numba(returns, 100)
        
        # OFI if bid/ask available
        ofi = None
        if 'bid_volume' in df.columns and 'ask_volume' in df.columns:
            ofi = order_flow_imbalance_numba(
                df['bid_volume'].values, df['ask_volume'].values, 20
            )
        
        # Kyle's lambda
        signed_vol = np.abs(returns) * np.sign(returns)
        kyle_lam = kyle_lambda_numba(returns, signed_vol, 50)
        
        return {
            "symbol": symbol,
            "labels": labels,
            "barrier_hit": barrier_hit,
            "holding": holding,
            "rv": rv,
            "bv": bv,
            "ofi": ofi,
            "kyle_lambda": kyle_lam,
            "n_bars": len(prices)
        }
    
    def batch_process_pairs(
        self,
        pairs_data: Dict[str, pd.DataFrame],
        max_workers: int = 4
    ) -> Dict[str, Dict]:
        """Process multiple pairs in parallel using Ray."""
        import ray
        
        if not ray.is_initialized():
            ray.init(num_cpus=max_workers, ignore_reinit_error=True)
        
        @ray.remote
        def process_single(symbol: str, df: pd.DataFrame):
            return self.process_pair_fast(symbol, df)
        
        futures = [process_single.remote(sym, df) for sym, df in pairs_data.items()]
        results = ray.get(futures)
        
        return {r["symbol"]: r for r in results}


# =============================================================================
# Example Usage
# =============================================================================

if __name__ == "__main__":
    import time
    
    # Generate test data
    np.random.seed(42)
    n = 100000
    dates = pd.date_range("2024-01-01", periods=n, freq="1min")
    price = 1.0800 + np.cumsum(np.random.randn(n) * 0.0001)
    
    df = pd.DataFrame({
        "datetime": dates,
        "open": price,
        "high": price + np.abs(np.random.randn(n) * 0.00005),
        "low": price - np.abs(np.random.randn(n) * 0.00005),
        "close": price,
        "volume": np.random.randint(100, 1000, n),
        "bid_volume": np.random.randint(50, 500, n),
        "ask_volume": np.random.randint(50, 500, n),
    })
    
    # Test Numba speed
    print("Testing Numba-accelerated functions...")
    
    start = time.time()
    labels, barrier, holding = triple_barrier_labels_numba(
        df['close'].values, 0.002, 0.001, 20
    )
    print(f"Triple-barrier (100K bars): {time.time() - start:.4f}s")
    
    start = time.time()
    rv = realized_volatility_numba(np.diff(np.log(df['close'].values)), 100)
    print(f"Realized vol (100K bars): {time.time() - start:.4f}s")
    
    # Test pipeline
    hp = HighPerformancePipeline()
    result = hp.process_pair_fast("EUR/USD", df)
    print(f"Pipeline result: {result['n_bars']} bars, {np.nanmean(result['rv']):.6f} RV")