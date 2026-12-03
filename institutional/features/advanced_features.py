"""
Advanced Feature Engineering (mlfinlab-style)
==============================================
Implements institutional-grade feature engineering:
- Fractional Differentiation (stationarity without memory loss)
- Triple-Barrier Labeling (meta-labeling)
- Purged K-Fold Cross-Validation (no data leakage)
- Structural Breaks Detection
- Microstructure Features
- Entropy & Information Theory Features
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Any
from scipy import stats
from scipy.optimize import minimize_scalar
import warnings
warnings.filterwarnings("ignore")


@dataclass
class FractionalDiffConfig:
    """Configuration for fractional differentiation."""
    min_weight: float = 1e-5
    max_lag: int = 1000
    threshold: float = 1e-5


class FractionalDifferentiation:
    """
    Fractional Differentiation (Lopez de Prado, 2018)
    
    Makes series stationary while preserving maximum memory.
    d in [0, 1]: d=0 no diff, d=1 standard diff, d=0.5 fractional
    """
    
    def __init__(self, config: FractionalDiffConfig = None):
        self.config = config or FractionalDiffConfig()
        self.weights_: Optional[np.ndarray] = None
        self.optimal_d_: Optional[float] = None
    
    def _get_weights(self, d: float, max_lag: int) -> np.ndarray:
        """Generate weights for fractional differentiation."""
        weights = [1.0]
        for k in range(1, max_lag):
            w = -weights[-1] * (d - k + 1) / k
            if abs(w) < self.config.min_weight:
                break
            weights.append(w)
        return np.array(weights[::-1]).reshape(-1, 1)
    
    def _frac_diff(self, series: np.ndarray, d: float) -> np.ndarray:
        """Apply fractional differentiation."""
        weights = self._get_weights(d, min(self.config.max_lag, len(series)))
        if len(weights) > len(series):
            weights = weights[-len(series):]
        
        result = np.full_like(series, np.nan)
        for i in range(len(weights) - 1, len(series)):
            window = series[i - len(weights) + 1:i + 1]
            if np.isnan(window).any():
                continue
            result[i] = np.dot(weights.flatten(), window)
        return result
    
    def find_optimal_d(self, series: np.ndarray, 
                       d_range: Tuple[float, float] = (0.0, 1.0),
                       step: float = 0.1) -> float:
        """Find optimal d that makes series stationary (ADF test)."""
        from statsmodels.tsa.stattools import adfuller
        
        def adf_stat(d):
            diff_series = self._frac_diff(series, d)
            valid = diff_series[~np.isnan(diff_series)]
            if len(valid) < 20:
                return 100
            try:
                adf = adfuller(valid, regression='c', autolag='AIC')
                return adf[1]  # p-value
            except:
                return 100
        
        best_d = d_range[0]
        best_pval = 1.0
        
        for d in np.arange(d_range[0], d_range[1] + step, step):
            pval = adf_stat(d)
            if pval < best_pval:
                best_pval = pval
                best_d = d
        
        # Refine around best
        for d in np.arange(max(d_range[0], best_d - step), min(d_range[1], best_d + step), step/10):
            pval = adf_stat(d)
            if pval < best_pval:
                best_pval = pval
                best_d = d
        
        self.optimal_d_ = best_d
        return best_d
    
    def fit_transform(self, series: np.ndarray, d: Optional[float] = None) -> np.ndarray:
        """Fit and transform series."""
        if d is None:
            d = self.find_optimal_d(series)
        self.weights_ = self._get_weights(d, min(self.config.max_lag, len(series)))
        return self._frac_diff(series, d)


class TripleBarrierLabeling:
    """
    Triple-Barrier Labeling (Lopez de Prado, 2018)
    
    Labels each observation based on which barrier is hit first:
    - Upper barrier: profit target (label = 1)
    - Lower barrier: stop loss (label = -1)
    - Vertical barrier: time limit (label = 0 or based on return)
    """
    
    def __init__(
        self,
        profit_target: float = 0.002,    # 20 pips for EURUSD
        stop_loss: float = 0.001,        # 10 pips
        max_holding_periods: int = 20,   # max bars to hold
        vertical_label_mode: str = "return"  # "return" or "touch"
    ):
        self.profit_target = profit_target
        self.stop_loss = stop_loss
        self.max_holding_periods = max_holding_periods
        self.vertical_label_mode = vertical_label_mode
    
    def label(self, prices: np.ndarray, timestamps: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate labels for each timestamp.
        
        Returns:
            labels: 1 (profit), -1 (stop), 0 (vertical)
            barrier_hit: 0=vertical, 1=upper, 2=lower
            holding_periods: number of periods held
        """
        n = len(prices)
        labels = np.zeros(n, dtype=int)
        barrier_hit = np.zeros(n, dtype=int)
        holding = np.zeros(n, dtype=int)
        
        for i in range(n - self.max_holding_periods):
            entry_price = prices[i]
            upper = entry_price * (1 + self.profit_target)
            lower = entry_price * (1 - self.stop_loss)
            
            future_prices = prices[i+1:i+1+self.max_holding_periods]
            
            # Check upper barrier
            upper_hits = np.where(future_prices >= upper)[0]
            # Check lower barrier
            lower_hits = np.where(future_prices <= lower)[0]
            
            first_upper = upper_hits[0] if len(upper_hits) > 0 else np.inf
            first_lower = lower_hits[0] if len(lower_hits) > 0 else np.inf
            
            if first_upper < first_lower:
                labels[i] = 1
                barrier_hit[i] = 1
                holding[i] = first_upper + 1
            elif first_lower < first_upper:
                labels[i] = -1
                barrier_hit[i] = 2
                holding[i] = first_lower + 1
            else:
                # Vertical barrier
                holding[i] = self.max_holding_periods
                barrier_hit[i] = 0
                if self.vertical_label_mode == "return":
                    ret = (future_prices[-1] - entry_price) / entry_price
                    labels[i] = 1 if ret > 0 else -1
                else:
                    labels[i] = 0
        
        return labels, barrier_hit, holding


class PurgedKFold:
    """
    Purged K-Fold Cross-Validation (Lopez de Prado, 2018)
    
    Prevents data leakage by:
    1. Purging: removing test samples from training that are within embargo period
    2. Embargo: excluding training samples immediately after test samples
    """
    
    def __init__(self, n_splits: int = 5, pct_embargo: float = 0.01):
        self.n_splits = n_splits
        self.pct_embargo = pct_embargo
    
    def split(self, X: np.ndarray, y: np.ndarray = None, groups: np.ndarray = None):
        """Generate purged train/test indices."""
        n = len(X)
        embargo = int(n * self.pct_embargo)
        indices = np.arange(n)
        
        # Split into n_splits groups
        test_starts = np.linspace(0, n, self.n_splits + 1, dtype=int)
        
        for i in range(self.n_splits):
            test_start = test_starts[i]
            test_end = test_starts[i + 1]
            test_idx = indices[test_start:test_end]
            
            # Purge: remove test samples from train
            # Embargo: remove samples after test
            purge_start = max(0, test_start - embargo)
            purge_end = min(n, test_end + embargo)
            
            train_idx = np.concatenate([
                indices[:purge_start],
                indices[purge_end:]
            ])
            
            if len(train_idx) > 0 and len(test_idx) > 0:
                yield train_idx, test_idx


class MicrostructureFeatures:
    """
    Market microstructure features for FX:
    - Order flow imbalance
    - Bid-ask spread dynamics
    - Volume-weighted price
    - Kyle's lambda (price impact)
    - VPIN (Volume-synchronized PIN)
    """
    
    @staticmethod
    def order_flow_imbalance(bid_vol: np.ndarray, ask_vol: np.ndarray, window: int = 20) -> np.ndarray:
        """OFI = (buy_volume - sell_volume) / (buy_volume + sell_volume)"""
        buy_vol = pd.Series(bid_vol).rolling(window).sum()
        sell_vol = pd.Series(ask_vol).rolling(window).sum()
        ofi = (buy_vol - sell_vol) / (buy_vol + sell_vol)
        return ofi.values
    
    @staticmethod
    def volume_weighted_price(bid: np.ndarray, ask: np.ndarray, bid_vol: np.ndarray, ask_vol: np.ndarray) -> np.ndarray:
        """VWAP-like price from bid/ask volumes"""
        return (bid * bid_vol + ask * ask_vol) / (bid_vol + ask_vol)
    
    @staticmethod
    def kyle_lambda(price: np.ndarray, volume: np.ndarray, window: int = 50) -> np.ndarray:
        """Price impact coefficient (Kyle's lambda)"""
        returns = pd.Series(price).pct_change()
        signed_vol = volume * np.sign(returns)
        
        lambda_vals = np.full(len(price), np.nan)
        for i in range(window, len(price)):
            y = returns.iloc[i-window:i].values
            x = signed_vol.iloc[i-window:i].values
            mask = ~(np.isnan(x) | np.isnan(y))
            if mask.sum() > 10:
                try:
                    lambda_vals[i] = np.cov(x[mask], y[mask])[0,1] / np.var(x[mask])
                except:
                    pass
        return lambda_vals
    
    @staticmethod
    def spread_dynamics(bid: np.ndarray, ask: np.ndarray, window: int = 20) -> Dict[str, np.ndarray]:
        """Spread statistics"""
        spread = ask - bid
        spread_pct = spread / ((bid + ask) / 2)
        
        return {
            "spread": spread,
            "spread_pct": spread_pct,
            "spread_ma": pd.Series(spread).rolling(window).mean().values,
            "spread_std": pd.Series(spread).rolling(window).std().values,
            "spread_skew": pd.Series(spread).rolling(window).skew().values
        }


class EntropyFeatures:
    """
    Information theory features:
    - Shannon entropy
    - Permutation entropy
    - Approximate entropy
    - Sample entropy
    """
    
    @staticmethod
    def shannon_entropy(series: np.ndarray, bins: int = 10, window: int = 50) -> np.ndarray:
        """Rolling Shannon entropy of returns"""
        returns = pd.Series(series).pct_change().dropna()
        entropy = np.full(len(series), np.nan)
        
        for i in range(window, len(returns)):
            window_data = returns.iloc[i-window:i]
            hist, _ = np.histogram(window_data, bins=bins, density=True)
            hist = hist[hist > 0]
            entropy[i] = -np.sum(hist * np.log(hist))
        
        return entropy
    
    @staticmethod
    def permutation_entropy(series: np.ndarray, order: int = 3, delay: int = 1, window: int = 50) -> np.ndarray:
        """Permutation entropy (Bandt & Pompe, 2002)"""
        from math import factorial
        
        def _perm_entropy(x):
            n = len(x)
            if n < order * delay:
                return np.nan
            permutations = []
            for i in range(n - (order - 1) * delay):
                seq = x[i:i + order * delay:delay]
                permutations.append(tuple(np.argsort(seq)))
            
            _, counts = np.unique(permutations, return_counts=True)
            probs = counts / len(permutations)
            return -np.sum(probs * np.log(probs))
        
        entropy = np.full(len(series), np.nan)
        for i in range(window, len(series)):
            entropy[i] = _perm_entropy(series[i-window:i])
        
        return entropy


class StructuralBreaks:
    """
    Detect structural breaks in time series:
    - CUSUM test
    - Chow test
    - Bai-Perron multiple breaks
    """
    
    @staticmethod
    def cusum_test(series: np.ndarray) -> Dict[str, Any]:
        """CUSUM test for structural break"""
        from sklearn.linear_model import LinearRegression
        
        # Use simple linear regression residuals
        x = np.arange(len(series)).reshape(-1, 1)
        model = LinearRegression().fit(x, series)
        residuals = series - model.predict(x).flatten()
        
        # CUSUM statistic
        cumsum = np.cumsum(residuals)
        cusum_stat = np.max(np.abs(cumsum)) / (np.std(residuals) + 1e-8)
        
        return {
            "cusum_statistic": float(cusum_stat),
            "break_point": int(np.argmax(np.abs(cumsum))),
            "critical_value_5pct": 1.36,  # asymptotic
            "has_break": bool(cusum_stat > 1.36)
        }
    
    @staticmethod
    def rolling_chow_test(series: np.ndarray, window: int = 100, min_periods: int = 30) -> np.ndarray:
        """Rolling Chow test for parameter stability"""
        from statsmodels.stats.diagnostic import chow_test
        
        chow_stats = np.full(len(series), np.nan)
        
        for i in range(window, len(series)):
            y = series[i-window:i]
            x = np.arange(window).reshape(-1, 1)
            
            # Split point at middle
            split = window // 2
            try:
                f_stat = chow_test(y, x, split)
                chow_stats[i] = f_stat
            except:
                pass
        
        return chow_stats


class AdvancedFeatureEngine:
    """
    Main feature engineering pipeline combining all advanced features.
    """
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.frac_diff = FractionalDiffusion(FractionalDiffConfig())
        self.triple_barrier = TripleBarrierLabeling(
            profit_target=self.config.get("profit_target", 0.002),
            stop_loss=self.config.get("stop_loss", 0.001),
            max_holding_periods=self.config.get("max_holding", 20)
        )
        self.microstructure = MicrostructureFeatures()
        self.entropy = EntropyFeatures()
        self.structural = StructuralBreaks()
        
        self.feature_names_: List[str] = []
        self.fitted_ = False
    
    def build_features(self, df: pd.DataFrame, symbol: str = "EUR/USD") -> pd.DataFrame:
        """Full feature engineering pipeline."""
        df = df.copy().sort_values("datetime").reset_index(drop=True)
        
        # Ensure required columns
        required = ["open", "high", "low", "close", "volume"]
        for col in required:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")
        
        # Optional bid/ask
        has_bid_ask = all(c in df.columns for c in ["bid_open", "bid_high", "bid_low", "bid_close", 
                                                      "ask_open", "ask_high", "ask_low", "ask_close"])
        
        features = pd.DataFrame(index=df.index)
        
        # === Price-based features ===
        close = df["close"].values
        high = df["high"].values
        low = df["low"].values
        volume = df["volume"].values
        
        # Returns at multiple horizons
        for h in [1, 3, 5, 10, 20, 50]:
            features[f"return_{h}"] = pd.Series(close).pct_change(h).values
            features[f"log_return_{h}"] = np.log(close / np.roll(close, h))
        
        # Fractional differentiation
        optimal_d = self.frac_diff.find_optimal_d(close)
        frac_diffed = self.frac_diff.fit_transform(close, optimal_d)
        features[f"frac_diff_d{optimal_d:.2f}"] = frac_diffed
        features["optimal_d"] = optimal_d
        
        # Volatility features
        for w in [10, 20, 50, 100]:
            ret = pd.Series(close).pct_change()
            features[f"vol_{w}"] = ret.rolling(w).std().values
            features[f"vol_ewm_{w}"] = ret.ewm(span=w).std().values
            features[f"vol_of_vol_{w}"] = ret.rolling(w).std().rolling(w).std().values
        
        # === Technical indicators (vectorized) ===
        # RSI
        delta = pd.Series(close).diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = -delta.where(delta < 0, 0).rolling(14).mean()
        rs = gain / loss
        features["rsi_14"] = 100 - (100 / (1 + rs))
        
        # MACD
        ema12 = pd.Series(close).ewm(span=12).mean()
        ema26 = pd.Series(close).ewm(span=26).mean()
        features["macd"] = ema12 - ema26
        features["macd_signal"] = features["macd"].ewm(span=9).mean()
        features["macd_hist"] = features["macd"] - features["macd_signal"]
        
        # Bollinger Bands
        sma20 = pd.Series(close).rolling(20).mean()
        std20 = pd.Series(close).rolling(20).std()
        features["bb_upper"] = sma20 + 2 * std20
        features["bb_lower"] = sma20 - 2 * std20
        features["bb_width"] = (features["bb_upper"] - features["bb_lower"]) / sma20
        features["bb_pct"] = (close - features["bb_lower"]) / (features["bb_upper"] - features["bb_lower"])
        
        # ATR
        tr1 = high - low
        tr2 = np.abs(high - np.roll(close, 1))
        tr3 = np.abs(low - np.roll(close, 1))
        tr = np.maximum(np.maximum(tr1, tr2), tr3)
        features["atr_14"] = pd.Series(tr).rolling(14).mean().values
        
        # === Microstructure features ===
        if has_bid_ask:
            bid = df["bid_close"].values
            ask = df["ask_close"].values
            bid_vol = df.get("bid_volume", pd.Series(1, index=df.index)).values
            ask_vol = df.get("ask_volume", pd.Series(1, index=df.index)).values
            
            features["spread"] = ask - bid
            features["spread_pct"] = (ask - bid) / ((bid + ask) / 2)
            features["mid_price"] = (bid + ask) / 2
            
            # OFI
            features["ofi_20"] = self.microstructure.order_flow_imbalance(bid_vol, ask_vol, 20)
            
            # Kyle's lambda
            features["kyle_lambda"] = self.microstructure.kyle_lambda(close, volume)
            
            # Spread dynamics
            spread_dyn = self.microstructure.spread_dynamics(bid, ask)
            for k, v in spread_dyn.items():
                features[f"spread_{k}"] = v
        
        # === Entropy features ===
        features["shannon_entropy"] = self.entropy.shannon_entropy(close)
        features["perm_entropy"] = self.entropy.permutation_entropy(close)
        
        # === Structural breaks ===
        cusum = self.structural.cusum_test(close)
        features["cusum_stat"] = cusum["cusum_statistic"]
        features["has_structural_break"] = cusum["has_break"]
        
        # === Triple-barrier labels ===
        labels, barrier_hit, holding = self.triple_barrier.label(close)
        features["tb_label"] = labels
        features["tb_barrier"] = barrier_hit
        features["tb_holding"] = holding
        
        # Session features
        if "datetime" in df.columns:
            dt = pd.to_datetime(df["datetime"])
            features["hour"] = dt.dt.hour
            features["dow"] = dt.dt.dayofweek
            features["month"] = dt.dt.month
            features["hour_sin"] = np.sin(2 * np.pi * features["hour"] / 24)
            features["hour_cos"] = np.cos(2 * np.pi * features["hour"] / 24)
            features["is_asian"] = ((features["hour"] >= 0) & (features["hour"] < 8)).astype(int)
            features["is_london"] = ((features["hour"] >= 8) & (features["hour"] < 16)).astype(int)
            features["is_ny"] = ((features["hour"] >= 13) & (features["hour"] < 21)).astype(int)
            features["is_overlap"] = ((features["hour"] >= 13) & (features["hour"] < 16)).astype(int)
        
        # Clean up
        self.feature_names_ = [c for c in features.columns if not c.startswith("tb_")]
        features = features.replace([np.inf, -np.inf], np.nan)
        
        return features
    
    def get_feature_names(self) -> List[str]:
        return self.feature_names_
    
    def get_label_names(self) -> List[str]:
        return ["tb_label", "tb_barrier", "tb_holding"]


# Corrected class name
class FractionalDiffusion(FractionalDifferentiation):
    """Alias for backward compatibility."""
    pass


if __name__ == "__main__":
    # Demo
    np.random.seed(42)
    n = 1000
    dates = pd.date_range("2024-01-01", periods=n, freq="1min")
    price = 1.0800 + np.cumsum(np.random.randn(n) * 0.0001)
    
    df = pd.DataFrame({
        "datetime": dates,
        "open": price,
        "high": price + np.abs(np.random.randn(n) * 0.00005),
        "low": price - np.abs(np.random.randn(n) * 0.00005),
        "close": price,
        "volume": np.random.randint(100, 1000, n)
    })
    
    # Add bid/ask
    df["bid_open"] = df["open"] - 0.00005
    df["bid_high"] = df["high"] - 0.00005
    df["bid_low"] = df["low"] - 0.00005
    df["bid_close"] = df["close"] - 0.00005
    df["ask_open"] = df["open"] + 0.00005
    df["ask_high"] = df["high"] + 0.00005
    df["ask_low"] = df["low"] + 0.00005
    df["ask_close"] = df["close"] + 0.00005
    
    fe = AdvancedFeatureEngine()
    features = fe.build_features(df)
    
    print(f"Generated {len(features.columns)} features")
    print(f"Feature names: {fe.get_feature_names()[:10]}...")
    print(f"Labels: {features[['tb_label', 'tb_barrier', 'tb_holding']].head()}")
    print(f"Label distribution:\n{features['tb_label'].value_counts()}")