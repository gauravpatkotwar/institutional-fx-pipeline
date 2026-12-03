"""
Institutional Data Ingestion Pipeline
======================================
Handles multiple data sources:
- HistData (tick/bar CSV)
- Dukascopy (tick data)
- OANDA API (live/historical)
- Crypto (Binance, Coinbase)
- Custom CSV/Parquet

Features:
- Automatic format detection
- Data validation & cleaning
- Gap detection & filling
- Corporate action adjustment (for equities)
- Storage in partitioned Parquet
"""

from __future__ import annotations

import os
import glob
import pandas as pd
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")


@dataclass
class DataConfig:
    """Data ingestion configuration."""
    source: str = "histdata"  # histdata, dukascopy, oanda, csv, parquet
    root_path: str = "/Users/gauravpatkotwar/Desktop"
    symbols: List[str] = None
    start_date: str = "2010-01-01"
    end_date: str = None
    frequency: str = "1min"  # tick, 1min, 5min, 15min, 1h, 4h, 1d
    output_dir: str = "data/processed"
    validate: bool = True
    fill_gaps: bool = True
    max_gap_minutes: int = 60


class DataIngester:
    """Base data ingester."""
    
    def __init__(self, config: DataConfig = None):
        self.config = config or DataConfig()
        self.output_dir = Path(self.config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def ingest(self) -> Dict[str, pd.DataFrame]:
        """Ingest data for all symbols."""
        raise NotImplementedError
    
    def _validate_data(self, df: pd.DataFrame, symbol: str) -> Tuple[pd.DataFrame, Dict]:
        """Validate and clean data."""
        issues = {"missing": 0, "duplicates": 0, "outliers": 0, "gaps": 0}
        
        # Ensure datetime index
        if "datetime" in df.columns:
            df = df.set_index("datetime")
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        
        # Remove duplicates
        dup_mask = df.index.duplicated(keep="first")
        if dup_mask.any():
            issues["duplicates"] = dup_mask.sum()
            df = df[~dup_mask]
        
        # Check for missing values
        missing = df.isnull().sum().sum()
        if missing > 0:
            issues["missing"] = missing
            if self.config.fill_gaps:
                df = df.interpolate(method="time", limit=self.config.max_gap_minutes)
        
        # Detect gaps
        expected_freq = self._infer_frequency(df)
        if expected_freq:
            full_range = pd.date_range(df.index[0], df.index[-1], freq=expected_freq)
            gaps = full_range.difference(df.index)
            issues["gaps"] = len(gaps)
            
            if self.config.fill_gaps and len(gaps) > 0:
                df = df.reindex(full_range).interpolate(method="time", limit=self.config.max_gap_minutes)
        
        # Outlier detection (IQR method)
        for col in df.select_dtypes(include=[np.number]).columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 3 * IQR
            upper = Q3 + 3 * IQR
            outliers = ((df[col] < lower) | (df[col] > upper)).sum()
            if outliers > 0:
                issues["outliers"] += outliers
                # Winsorize
                df[col] = df[col].clip(lower, upper)
        
        return df, issues
    
    def _infer_frequency(self, df: pd.DataFrame) -> Optional[str]:
        """Infer data frequency."""
        if len(df) < 3:
            return None
        diffs = df.index.to_series().diff().dropna()
        mode_diff = diffs.mode()
        if len(mode_diff) > 0:
            return mode_diff[0]
        return None
    
    def _save_partitioned(self, data: Dict[str, pd.DataFrame], prefix: str = ""):
        """Save data partitioned by symbol and year."""
        for symbol, df in data.items():
            sym_clean = symbol.replace("/", "_")
            for year, group in df.groupby(df.index.year):
                path = self.output_dir / f"{prefix}{sym_clean}_{year}.parquet"
                group.to_parquet(path)
                print(f"  Saved {len(group)} rows to {path}")


class HistDataIngester(DataIngester):
    """
    Ingest HistData CSV files.
    
    Expected format: HISTDATA_{SYMBOL}/YYYY/DAT_ASCII_{SYMBOL}_M1_YYYYMM.csv
    Columns: DateTime, Bid, Ask, Volume
    """
    
    def __init__(self, config: DataConfig = None):
        super().__init__(config)
        self.pairs = self.config.symbols or [
            "EURUSD", "GBPUSD", "USDJPY", "USDCHF",
            "AUDUSD", "USDCAD", "NZDUSD", "EURGBP"
        ]
    
    def ingest(self) -> Dict[str, pd.DataFrame]:
        """Ingest all HistData pairs."""
        all_data = {}
        
        for pair in self.pairs:
            print(f"\nIngesting {pair}...")
            df = self._ingest_pair(pair)
            
            if df is not None and len(df) > 0:
                # Validate
                df, issues = self._validate_data(df, pair)
                print(f"  Issues: {issues}")
                
                # Convert to standard format
                df = self._standardize_columns(df, pair)
                all_data[pair] = df
        
        # Save
        self._save_partitioned(all_data, "histdata_")
        
        # Also save merged
        self._save_merged(all_data)
        
        return all_data
    
    def _ingest_pair(self, pair: str) -> Optional[pd.DataFrame]:
        """Ingest single pair from HistData CSVs."""
        pattern = str(Path(self.config.root_path) / f"HISTDATA_{pair}" / "**" / "*.csv")
        files = sorted(glob.glob(pattern, recursive=True))
        
        if not files:
            print(f"  No files found for {pair}")
            return None
        
        print(f"  Found {len(files)} files")
        
        dfs = []
        for f in files:
            try:
                df = pd.read_csv(f, header=None,
                               names=["datetime_str", "bid", "ask", "volume"],
                               dtype={"datetime_str": str, "bid": float, "ask": float, "volume": float})
                
                # Parse datetime: YYYYMMDD HHMMSSmmm
                df["datetime"] = pd.to_datetime(df["datetime_str"], format="%Y%m%d %H%M%S%f")
                df = df.drop("datetime_str", axis=1)
                
                # Mid price
                df["mid"] = (df["bid"] + df["ask"]) / 2
                
                dfs.append(df[["datetime", "mid", "bid", "ask", "volume"]])
            except Exception as e:
                print(f"  Error reading {f}: {e}")
        
        if not dfs:
            return None
        
        combined = pd.concat(dfs, ignore_index=True)
        combined = combined.sort_values("datetime").reset_index(drop=True)
        
        # Resample to target frequency
        combined = combined.set_index("datetime")
        
        # OHLCV from mid
        ohlc = combined["mid"].resample(self.config.frequency).ohlc()
        ohlc.columns = ["open", "high", "low", "close"]
        
        # Volume
        vol = combined["volume"].resample(self.config.frequency).sum()
        ohlc["volume"] = vol
        
        # Bid/Ask OHLC
        for side in ["bid", "ask"]:
            side_ohlc = combined[side].resample(self.config.frequency).ohlc()
            for col in ["open", "high", "low", "close"]:
                ohlc[f"{side}_{col}"] = side_ohlc[col]
        
        # Spread in pips
        pip_size = 0.01 if "JPY" in pair else 0.0001
        ohlc["spread_pips"] = ((ohlc["ask_close"] - ohlc["bid_close"]) / pip_size).round(1)
        
        # Pair column
        ohlc["pair"] = pair[:3] + "/" + pair[3:]
        
        # Drop NaN
        ohlc = ohlc.dropna(subset=["open", "high", "low", "close"])
        ohlc = ohlc.reset_index()
        
        return ohlc
    
    def _standardize_columns(self, df: pd.DataFrame, pair: str) -> pd.DataFrame:
        """Standardize column names and format."""
        df = df.copy()
        
        # Ensure required columns
        required = ["datetime", "open", "high", "low", "close", "volume", "pair"]
        for col in required:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")
        
        # Sort
        df = df.sort_values("datetime").reset_index(drop=True)
        
        # Filter date range
        if self.config.start_date:
            df = df[df["datetime"] >= self.config.start_date]
        if self.config.end_date:
            df = df[df["datetime"] <= self.config.end_date]
        
        return df
    
    def _save_merged(self, data: Dict[str, pd.DataFrame]):
        """Save merged dataset."""
        if not data:
            return
        
        merged = pd.concat(data.values(), ignore_index=True)
        merged = merged.sort_values(["pair", "datetime"]).reset_index(drop=True)
        
        path = self.output_dir / "histdata_merged.parquet"
        merged.to_parquet(path, index=False)
        print(f"\nSaved merged data: {len(merged)} rows to {path}")


class CSVIngester(DataIngester):
    """Ingest generic CSV files."""
    
    def __init__(self, config: DataConfig = None, column_mapping: Dict[str, str] = None):
        super().__init__(config)
        self.column_mapping = column_mapping or {}
    
    def ingest(self, file_paths: List[str] = None) -> Dict[str, pd.DataFrame]:
        """Ingest CSV files."""
        if file_paths is None:
            # Auto-discover
            pattern = str(Path(self.config.root_path) / "*.csv")
            file_paths = glob.glob(pattern)
        
        all_data = {}
        
        for f in file_paths:
            try:
                df = pd.read_csv(f)
                
                # Apply column mapping
                if self.column_mapping:
                    df = df.rename(columns=self.column_mapping)
                
                # Infer symbol from filename
                symbol = Path(f).stem
                
                # Validate
                df, issues = self._validate_data(df, symbol)
                print(f"{symbol}: {issues}")
                
                all_data[symbol] = df
            except Exception as e:
                print(f"Error reading {f}: {e}")
        
        self._save_partitioned(all_data, "csv_")
        return all_data


class OANDAIngester(DataIngester):
    """
    Ingest data from OANDA API.
    
    Requires OANDA_API_KEY and OANDA_ACCOUNT_ID environment variables.
    """
    
    def __init__(self, config: DataConfig = None):
        super().__init__(config)
        self.api_key = os.getenv("OANDA_API_KEY")
        self.account_id = os.getenv("OANDA_ACCOUNT_ID")
        
        if not self.api_key or not self.account_id:
            print("Warning: OANDA credentials not found in environment")
    
    def ingest(self) -> Dict[str, pd.DataFrame]:
        """Fetch data from OANDA."""
        try:
            import oandapyV20
            from oandapyV20.endpoints.instruments import InstrumentsCandles
        except ImportError:
            raise ImportError("oandapyV20 required: pip install oandapyV20")
        
        client = oandapyV20.API(access_token=self.api_key)
        
        pairs = self.config.symbols or ["EUR_USD", "GBP_USD", "USD_JPY", "AUD_USD", "USD_CAD"]
        granularity = self._frequency_to_oanda(self.config.frequency)
        
        all_data = {}
        
        for pair in pairs:
            print(f"Fetching {pair} from OANDA...")
            
            params = {
                "granularity": granularity,
                "from": self.config.start_date,
                "to": self.config.end_date or datetime.now().strftime("%Y-%m-%d"),
                "price": "MBA",  # Mid, Bid, Ask
            }
            
            r = InstrumentsCandles(instrument=pair, params=params)
            client.request(r)
            
            candles = r.response["candles"]
            
            rows = []
            for c in candles:
                if not c["complete"]:
                    continue
                
                row = {"datetime": c["time"]}
                
                for price_type in ["mid", "bid", "ask"]:
                    if price_type in c:
                        p = c[price_type]
                        row[f"{price_type}_open"] = float(p["o"])
                        row[f"{price_type}_high"] = float(p["h"])
                        row[f"{price_type}_low"] = float(p["l"])
                        row[f"{price_type}_close"] = float(p["c"])
                
                row["volume"] = int(c["volume"])
                rows.append(row)
            
            df = pd.DataFrame(rows)
            df["datetime"] = pd.to_datetime(df["datetime"])
            df["pair"] = pair.replace("_", "/")
            
            df, issues = self._validate_data(df, pair)
            print(f"  {pair}: {len(df)} candles, issues: {issues}")
            
            all_data[pair] = df
        
        self._save_partitioned(all_data, "oanda_")
        return all_data
    
    def _frequency_to_oanda(self, freq: str) -> str:
        mapping = {
            "tick": "S5",  # Not really tick, 5-second
            "1min": "M1",
            "5min": "M5",
            "15min": "M15",
            "30min": "M30",
            "1h": "H1",
            "4h": "H4",
            "1d": "D",
        }
        return mapping.get(freq, "M1")


class DataValidator:
    """Validate data quality across sources."""
    
    @staticmethod
    def compare_sources(data1: pd.DataFrame, data2: pd.DataFrame, 
                        symbol: str, tolerance: float = 0.001) -> Dict:
        """Compare two data sources for same symbol."""
        # Align on datetime
        df1 = data1.set_index("datetime")["close"]
        df2 = data2.set_index("datetime")["close"]
        
        # Resample to common frequency
        common_idx = df1.index.intersection(df2.index)
        df1 = df1.loc[common_idx]
        df2 = df2.loc[common_idx]
        
        if len(df1) == 0:
            return {"error": "No overlapping data"}
        
        diff = (df1 - df2).abs()
        rel_diff = diff / df1
        
        return {
            "n_points": len(df1),
            "max_abs_diff": diff.max(),
            "mean_abs_diff": diff.mean(),
            "max_rel_diff": rel_diff.max(),
            "mean_rel_diff": rel_diff.mean(),
            "within_tolerance": (rel_diff <= tolerance).all(),
            "correlation": df1.corr(df2)
        }
    
    @staticmethod
    def check_data_quality(df: pd.DataFrame) -> Dict:
        """Comprehensive data quality check."""
        issues = []
        
        # Check datetime
        if "datetime" in df.columns:
            dt = pd.to_datetime(df["datetime"])
            if not dt.is_monotonic_increasing:
                issues.append("Datetime not sorted")
            if dt.duplicated().any():
                issues.append("Duplicate timestamps")
        
        # Check OHLC consistency
        if all(c in df.columns for c in ["open", "high", "low", "close"]):
            invalid = (df["high"] < df["low"]).any()
            if invalid:
                issues.append("High < Low")
            
            invalid = ((df["open"] > df["high"]) | (df["open"] < df["low"])).any()
            if invalid:
                issues.append("Open outside High/Low")
            
            invalid = ((df["close"] > df["high"]) | (df["close"] < df["low"])).any()
            if invalid:
                issues.append("Close outside High/Low")
        
        # Check volume
        if "volume" in df.columns:
            if (df["volume"] < 0).any():
                issues.append("Negative volume")
            if (df["volume"] == 0).all():
                issues.append("All zero volume")
        
        # Check spreads
        if all(c in df.columns for c in ["bid_close", "ask_close"]):
            if (df["ask_close"] <= df["bid_close"]).any():
                issues.append("Bid >= Ask")
        
        return {
            "n_rows": len(df),
            "date_range": (df["datetime"].min(), df["datetime"].max()) if "datetime" in df.columns else None,
            "issues": issues,
            "quality_score": max(0, 100 - len(issues) * 10)
        }


def load_processed_data(data_dir: str, symbols: List[str] = None, 
                        start: str = None, end: str = None) -> Dict[str, pd.DataFrame]:
    """Load processed parquet files."""
    path = Path(data_dir)
    files = list(path.glob("*.parquet"))
    
    if not files:
        return {}
    
    # Group by symbol
    data = {}
    for f in files:
        # Parse symbol from filename
        parts = f.stem.split("_")
        if len(parts) >= 2:
            symbol = parts[0] + "/" + parts[1] if len(parts[1]) == 3 else parts[0]
        else:
            symbol = parts[0]
        
        if symbols and symbol not in symbols:
            continue
        
        df = pd.read_parquet(f)
        
        if start:
            df = df[df["datetime"] >= start]
        if end:
            df = df[df["datetime"] <= end]
        
        if symbol in data:
            data[symbol] = pd.concat([data[symbol], df]).sort_values("datetime").reset_index(drop=True)
        else:
            data[symbol] = df
    
    return data


# Example usage
if __name__ == "__main__":
    config = DataConfig(
        source="histdata",
        root_path="/Users/gauravpatkotwar/Desktop",
        symbols=["EURUSD", "GBPUSD", "USDJPY"],
        frequency="1min",
        output_dir="/Users/gauravpatkotwar/Desktop/FxProject/institutional/data/processed"
    )
    
    ingester = HistDataIngester(config)
    data = ingester.ingest()
    
    for symbol, df in data.items():
        print(f"\n{symbol}: {len(df)} bars")
        print(f"  Date range: {df['datetime'].min()} to {df['datetime'].max()}")
        print(f"  Columns: {df.columns.tolist()}")
        print(f"  Sample:\n{df.head()}")