"""
Automated Feature Engineering
==============================
Integrates tsfresh, sktime, pandas-ta, PyWavelets for systematic feature extraction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

try:
    from tsfresh import extract_features, select_features
    from tsfresh.feature_extraction import ComprehensiveFCParameters, EfficientFCParameters
    from tsfresh.utilities.dataframe_functions import impute
    HAS_TSFRESH = True
except ImportError:
    HAS_TSFRESH = False

try:
    import sktime
    from sktime.transformations.panel import RandomIntervals
    from sktime.transformations.series import (
        Detrender, Differencer, LogTransformer, 
        FittedParamExtractor, BoxCoxTransformer
    )
    from sktime.utils.validation.series import check_series
    HAS_SKTIME = True
except ImportError:
    HAS_SKTIME = False

try:
    import pandas_ta as ta
    HAS_PANDAS_TA = True
except ImportError:
    HAS_PANDAS_TA = False

try:
    import pywt
    HAS_PYWT = True
except ImportError:
    HAS_PYWT = False

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any, Union
from scipy import signal
from scipy.stats import entropy


@dataclass
class FeatureConfig:
    """Configuration for automated feature engineering."""
    # TSFresh
    use_tsfresh: bool = True
    tsfresh_kind: str = "efficient"  # "comprehensive" or "efficient"
    tsfresh_n_jobs: int = 4
    
    # sktime
    use_sktime: bool = True
    
    # pandas-ta
    use_pandas_ta: bool = True
    ta_strategy: str = "All"  # "All", "Momentum", "Trend", "Volatility", "Volume"
    
    # PyWavelets
    use_wavelets: bool = True
    wavelet: str = "db4"  # Daubechies 4
    max_level: int = 5
    
    # Custom
    rolling_windows: List[int] = None
    target_horizons: List[int] = None
    
    def __post_init__(self):
        if self.rolling_windows is None:
            self.rolling_windows = [10, 20, 50, 100, 200]
        if self.target_horizons is None:
            self.target_horizons = [1, 3, 5, 10, 20]


class AutomatedFeatureExtractor:
    """
    Automated feature extraction combining:
    - tsfresh: 700+ statistical features with hypothesis test filtering
    - sktime: Time series transformation pipelines
    - pandas-ta: 130+ technical indicators
    - PyWavelets: Multi-resolution decomposition
    """
    
    def __init__(self, config: FeatureConfig = None):
        self.config = config or FeatureConfig()
        self._tsfresh_fc_parameters = None
        self._feature_names = []
        self._selected_features = None
        
        # Initialize tsfresh parameters
        if self.config.use_tsfresh and HAS_TSFRESH:
            if self.config.tsfresh_kind == "comprehensive":
                self._tsfresh_fc_parameters = ComprehensiveFCParameters()
            else:
                self._tsfresh_fc_parameters = EfficientFCParameters()
    
    def extract_tsfresh_features(
        self, 
        df: pd.DataFrame, 
        value_col: str = "close",
        id_col: str = "symbol",
        time_col: str = "datetime"
    ) -> pd.DataFrame:
        """Extract features using tsfresh with automatic relevance filtering."""
        if not HAS_TSFRESH:
            return pd.DataFrame()
        
        # Prepare data in tsfresh format
        df_ts = df.copy()
        df_ts = df_ts.sort_values([id_col, time_col])
        
        features_list = []
        
        for horizon in self.config.target_horizons:
            # Create return series
            returns = df_ts.groupby(id_col)[value_col].transform(
                lambda x: np.log(x / x.shift(horizon))
            )
            
            # Create the time series for tsfresh (one row per time step)
            temp = pd.DataFrame({
                id_col: df_ts[id_col].values,
                time_col: df_ts[time_col].values,
                "return": returns.values
            }).dropna()
            
            if len(temp) > 0:
                # Extract features on the return series
                extracted = extract_features(
                    temp,
                    column_id=id_col,
                    column_sort=time_col,
                    column_value="return",
                    default_fc_parameters=self._tsfresh_fc_parameters,
                    n_jobs=self.config.tsfresh_n_jobs,
                    disable_progressbar=True
                )
                
                # Add horizon suffix
                extracted.columns = [f"{c}_h{horizon}" for c in extracted.columns]
                features_list.append(extracted)
        
        if features_list:
            return pd.concat(features_list, axis=1)
        return pd.DataFrame()
    
    def extract_sktime_features(
        self, 
        series: pd.Series,
        windows: List[int] = None
    ) -> pd.DataFrame:
        """Extract features using sktime transformations."""
        if not HAS_SKTIME:
            return pd.DataFrame()
        
        if windows is None:
            windows = self.config.rolling_windows
        
        features = pd.DataFrame(index=series.index)
        
        # Rolling statistical features
        for w in windows:
            roll = series.rolling(w)
            features[f"sktime_mean_{w}"] = roll.mean()
            features[f"sktime_std_{w}"] = roll.std()
            features[f"sktime_skew_{w}"] = roll.skew()
            features[f"sktime_kurt_{w}"] = roll.kurt()
            features[f"sktime_min_{w}"] = roll.min()
            features[f"sktime_max_{w}"] = roll.max()
            features[f"sktime_median_{w}"] = roll.median()
            features[f"sktime_q25_{w}"] = roll.quantile(0.25)
            features[f"sktime_q75_{w}"] = roll.quantile(0.75)
            features[f"sktime_iqr_{w}"] = features[f"sktime_q75_{w}"] - features[f"sktime_q25_{w}"]
            
            # Autocorrelation
            features[f"sktime_autocorr_1_{w}"] = roll.apply(lambda x: pd.Series(x).autocorr(lag=1))
            features[f"sktime_autocorr_2_{w}"] = roll.apply(lambda x: pd.Series(x).autocorr(lag=2))
        
        return features
    
    def extract_pandas_ta_features(
        self, 
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """Extract 130+ technical indicators using pandas-ta (v0.3+ API)."""
        if not HAS_PANDAS_TA:
            return pd.DataFrame()
        
        # Ensure required columns
        required = ["open", "high", "low", "close", "volume"]
        if not all(c in df.columns for c in required):
            return pd.DataFrame()
        
        # Create a copy for TA
        ta_df = df.copy()
        
        # Apply indicators individually (pandas-ta v0.3+ API)
        try:
            # Use the indicators property to add all indicators
            ta_df.ta.indicators(
                open=ta_df["open"],
                high=ta_df["high"],
                low=ta_df["low"],
                close=ta_df["close"],
                volume=ta_df["volume"]
            )
        except:
            # Fallback: add indicators individually
            try:
                ta_df["RSI"] = ta_df.ta.rsi(length=14)
                macd = ta_df.ta.macd()
                if macd is not None:
                    for c in macd.columns:
                        ta_df[f"MACD_{c}"] = macd[c]
                bbands = ta_df.ta.bbands()
                if bbands is not None:
                    for c in bbands.columns:
                        ta_df[f"BB_{c}"] = bbands[c]
                ta_df["ATR"] = ta_df.ta.atr()
                adx = ta_df.ta.adx()
                if adx is not None:
                    for c in adx.columns:
                        ta_df[f"ADX_{c}"] = adx[c]
                ta_df["OBV"] = ta_df.ta.obv()
                ta_df["VWAP"] = ta_df.ta.vwap()
                stoch = ta_df.ta.stoch()
                if stoch is not None:
                    for c in stoch.columns:
                        ta_df[f"STOCH_{c}"] = stoch[c]
                ta_df["CCI"] = ta_df.ta.cci()
                ta_df["WILLR"] = ta_df.ta.willr()
            except:
                pass
        
        # Get only the new TA columns
        original_cols = set(df.columns)
        ta_cols = [c for c in ta_df.columns if c not in original_cols]
        
        return ta_df[ta_cols] if ta_cols else pd.DataFrame()
    
    def extract_wavelet_features(
        self, 
        series: pd.Series,
        wavelet: str = None,
        max_level: int = None
    ) -> pd.DataFrame:
        """Extract multi-resolution features using wavelet decomposition."""
        if not HAS_PYWT:
            return pd.DataFrame()
        
        if wavelet is None:
            wavelet = self.config.wavelet
        if max_level is None:
            max_level = self.config.max_level
        
        features = pd.DataFrame(index=series.index)
        values = series.values
        
        # Wavelet decomposition
        coeffs = pywt.wavedec(values, wavelet, level=max_level)
        
        # Approximation coefficients (low frequency - trend)
        cA = coeffs[0]
        # Detail coefficients (high frequency - noise/trades)
        cD = coeffs[1:]
        
        # Interpolate back to original length
        for i, detail in enumerate(cD):
            # Upsample to match original series
            upsampled = pywt.upcoef('d', detail, wavelet, level=i+1, take=len(values))
            if len(upsampled) == len(values):
                features[f"wavelet_detail_{i+1}"] = upsampled
        
        # Approximation
        approx = pywt.upcoef('a', cA, wavelet, level=max_level, take=len(values))
        if len(approx) == len(values):
            features[f"wavelet_approx_{max_level}"] = approx
        
        # Wavelet energy at each level
        for i, detail in enumerate(cD):
            energy = np.sum(detail ** 2)
            features[f"wavelet_energy_{i+1}"] = energy
        
        # Wavelet entropy
        for i, detail in enumerate(cD):
            # Normalize to get probability distribution
            p = np.abs(detail) / (np.sum(np.abs(detail)) + 1e-10)
            ent = entropy(p + 1e-10)
            features[f"wavelet_entropy_{i+1}"] = ent
        
        return features
    
    def extract_custom_financial_features(
        self, 
        df: pd.DataFrame,
        symbol: str = None
    ) -> pd.DataFrame:
        """Extract custom financial features specific to FX."""
        features = pd.DataFrame(index=df.index)
        
        # Ensure required columns
        if "close" not in df.columns:
            return features
        
        close = df["close"]
        high = df.get("high", close)
        low = df.get("low", close)
        volume = df.get("volume", pd.Series(1, index=df.index))
        
        # Pip size
        pip_size = 0.01 if "JPY" in str(symbol) else 0.0001
        
        # Returns
        for h in self.config.target_horizons:
            features[f"return_{h}"] = np.log(close / close.shift(h))
            features[f"log_return_{h}"] = np.log(close / close.shift(h))
        
        # Volatility
        for w in self.config.rolling_windows:
            ret = close.pct_change()
            features[f"vol_{w}"] = ret.rolling(w).std()
            features[f"vol_ewm_{w}"] = ret.ewm(span=w).std()
            features[f"vol_of_vol_{w}"] = ret.rolling(w).std().rolling(w).std()
        
        # Spread in pips
        if "bid_close" in df.columns and "ask_close" in df.columns:
            features["spread_pips"] = ((df["ask_close"] - df["bid_close"]) / pip_size).round(1)
            features["mid_price"] = (df["bid_close"] + df["ask_close"]) / 2
        
        # Volume features
        if "volume" in df.columns:
            for w in self.config.rolling_windows:
                features[f"vol_mean_{w}"] = df["volume"].rolling(w).mean()
                features[f"vol_std_{w}"] = df["volume"].rolling(w).std()
                features[f"vol_ratio_{w}"] = df["volume"] / df["volume"].rolling(w).mean()
        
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
        
        return features
    
    def extract_all(
        self, 
        df: pd.DataFrame,
        symbol: str = None
    ) -> pd.DataFrame:
        """Extract all available features."""
        all_features = []
        
        # Custom financial features (always fast)
        print("  Extracting custom financial features...")
        custom = self.extract_custom_financial_features(df, symbol)
        if len(custom) > 0:
            all_features.append(custom)
        
        # pandas-ta (fast, 130+ indicators)
        if self.config.use_pandas_ta and HAS_PANDAS_TA:
            print("  Extracting pandas-ta indicators...")
            ta_feats = self.extract_pandas_ta_features(df)
            if len(ta_feats) > 0:
                all_features.append(ta_feats)
        
        # PyWavelets
        if self.config.use_wavelets and HAS_PYWT:
            print("  Extracting wavelet features...")
            wavelet = self.extract_wavelet_features(df["close"])
            if len(wavelet) > 0:
                all_features.append(wavelet)
        
        # TSFresh (slower but comprehensive) - returns 1 row per symbol, not per timestep
        # Use as a separate step if needed, not in main feature pipeline
        # if self.config.use_tsfresh and HAS_TSFRESH:
        #     print("  Extracting tsfresh features (this may take a while)...")
        #     tsfresh_feats = self.extract_tsfresh_features(df)
        #     if len(tsfresh_feats) > 0:
        #         all_features.append(tsfresh_feats)
        
        # sktime
        if self.config.use_sktime and HAS_SKTIME:
            print("  Extracting sktime features...")
            sktime_feats = self.extract_sktime_features(df["close"])
            if len(sktime_feats) > 0:
                all_features.append(sktime_feats)
        
        # Combine all
        if all_features:
            combined = pd.concat(all_features, axis=1)
            combined = combined.replace([np.inf, -np.inf], np.nan)
            # Forward fill then backfill to handle NaN from rolling windows
            combined = combined.ffill().bfill()
            self._feature_names = list(combined.columns)
            return combined
        
        return pd.DataFrame()
    
    def select_relevant_features(
        self, 
        X: pd.DataFrame, 
        y: pd.Series,
        fdr_level: float = 0.05
    ) -> pd.DataFrame:
        """Select relevant features using tsfresh's hypothesis test filtering."""
        if not HAS_TSFRESH:
            return X
        
        # Handle NaN values - tsfresh requires no NaN
        # Drop columns with >50% NaN, forward fill the rest
        nan_ratio = X.isnull().mean()
        cols_to_drop = nan_ratio[nan_ratio > 0.5].index.tolist()
        if cols_to_drop:
            print(f"  Dropping {len(cols_to_drop)} columns with >50% NaN")
            X = X.drop(columns=cols_to_drop)
        
        # Forward fill then backfill remaining NaN
        X = X.ffill().bfill()
        
        print(f"  Selecting relevant features (FDR={fdr_level})....")
        X_selected = select_features(X, y, fdr_level=fdr_level, n_jobs=self.config.tsfresh_n_jobs)
        self._selected_features = list(X_selected.columns)
        print(f"  Selected {len(X_selected.columns)} / {len(X.columns)} features")
        return X_selected
    
    def get_feature_names(self) -> List[str]:
        return self._feature_names
    
    def get_selected_features(self) -> Optional[List[str]]:
        return self._selected_features


# =============================================================================
# Integrated Feature Pipeline
# =============================================================================

class AutomatedFeaturePipeline:
    """
    High-level pipeline combining all automated feature extraction
    with target generation and feature selection.
    """
    
    def __init__(
        self,
        config: FeatureConfig = None,
        profit_target_pips: int = 20,
        stop_loss_pips: int = 10,
        max_holding: int = 20
    ):
        self.config = config or FeatureConfig()
        self.profit_target_pips = profit_target_pips
        self.stop_loss_pips = stop_loss_pips
        self.max_holding = max_holding
        self.extractor = AutomatedFeatureExtractor(self.config)
        self.feature_names = []
        self.selected_features = None
    
    def build_features(
        self, 
        df: pd.DataFrame, 
        symbol: str = None,
        select_features: bool = True,
        fdr_level: float = 0.05
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Full feature engineering pipeline:
        1. Extract all automated features
        2. Generate triple-barrier labels
        3. Select relevant features (optional)
        
        Returns:
            X: Feature matrix
            y: Labels
        """
        print(f"Building features for {symbol or 'data'}...")
        
        # Extract features
        X = self.extractor.extract_all(df, symbol)
        
        if len(X) == 0:
            raise ValueError("No features extracted!")
        
        print(f"  Extracted {len(X.columns)} raw features")
        
        # Generate triple-barrier labels
        pip_size = 0.01 if "JPY" in str(symbol) else 0.0001
        profit_target = self.profit_target_pips * pip_size
        stop_loss = self.stop_loss_pips * pip_size
        
        labels, barrier_hit, holding = self._triple_barrier_labels(
            df["close"].values, profit_target, stop_loss, self.max_holding
        )
        
        # Align
        common_idx = X.index.intersection(pd.Series(labels, index=df.index).dropna().index)
        X = X.loc[common_idx]
        y = pd.Series(labels, index=df.index).loc[common_idx]
        
        # Remove unlabeled (vertical barrier)
        mask = y != 0
        X = X[mask]
        y = y[mask]
        
        # Map from [-1, 1] to [0, 1, 2]
        y = y + 1
        
        # Feature selection
        if select_features and len(X) > 100:
            X = self.extractor.select_relevant_features(X, y, fdr_level=fdr_level)
            self.selected_features = self.extractor.get_selected_features()
        
        self.feature_names = list(X.columns)
        
        print(f"  Final features: {len(X.columns)}, Samples: {len(X)}")
        print(f"  Label distribution: {y.value_counts().to_dict()}")
        
        return X, y
    
    def _triple_barrier_labels(
        self, 
        prices: np.ndarray, 
        profit_target: float, 
        stop_loss: float, 
        max_holding: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate triple-barrier labels."""
        from institutional.core.high_performance import triple_barrier_labels_numba
        return triple_barrier_labels_numba(prices, profit_target, stop_loss, max_holding)
    
    def get_feature_names(self) -> List[str]:
        return self.feature_names
    
    def get_selected_features(self) -> Optional[List[str]]:
        return self.selected_features


# =============================================================================
# Example Usage
# =============================================================================

if __name__ == "__main__":
    # Generate test data
    np.random.seed(42)
    n = 5000
    dates = pd.date_range("2024-01-01", periods=n, freq="1min")
    price = 1.0800 + np.cumsum(np.random.randn(n) * 0.0001)
    
    df = pd.DataFrame({
        "datetime": dates,
        "open": price,
        "high": price + np.abs(np.random.randn(n) * 0.00005),
        "low": price - np.abs(np.random.randn(n) * 0.00005),
        "close": price,
        "volume": np.random.randint(100, 1000, n),
        "bid_close": price - 0.00005,
        "ask_close": price + 0.00005,
        "pair": "EUR/USD"
    })
    
    # Test automated features
    config = FeatureConfig(
        use_tsfresh=True,
        tsfresh_kind="efficient",
        use_pandas_ta=True,
        use_wavelets=True,
        use_sktime=True,
        rolling_windows=[20, 50, 100],
        target_horizons=[1, 5, 10]
    )
    
    pipeline = AutomatedFeaturePipeline(config)
    X, y = pipeline.build_features(df, "EUR/USD", select_features=False)
    
    print(f"\nFinal: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Label distribution: {pd.Series(y).value_counts().to_dict()}")
    print(f"Sample features: {list(X.columns[:10])}")