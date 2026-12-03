"""
Per-Pair Independent Pipeline Runner
=====================================
Modular architecture where each currency pair runs through an isolated pipeline
with pair-specific models, features, and risk limits.

Usage:
    python -m institutional.pipeline_per_pair --symbol EURUSD --config configs/eurusd.yaml
    # Or run all pairs in parallel:
    python -m institutional.pipeline_per_pair --all
"""

from __future__ import annotations

import argparse
import yaml
import json
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Any
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# Import institutional modules
from institutional.data.ingestion import HistDataIngester, DataConfig, load_processed_data
from institutional.features.advanced_features import AdvancedFeatureEngine
from institutional.models.volatility_regime import (
    GARCHModel, GARCHConfig, RealizedVolatility, RegimeModel, VolatilityForecaster
)
from institutional.models.ml_pipeline import MLPipeline, ModelConfig, PurgedKFoldCV, evaluate_model
from institutional.portfolio.optimization import (
    HRPOptimizer, RiskParityOptimizer, MeanVarianceOptimizer,
    PortfolioConfig, PortfolioRiskManager
)
from institutional.rl.trading_env import FXTradingEnv, TradingEnvConfig
from institutional.core.event_engine import BacktestEngine, Order, OrderSide, OrderType, PerLotCommission, FixedSlippage


@dataclass
class PairConfig:
    """Configuration for a single currency pair pipeline."""
    # Symbol
    symbol: str  # e.g., "EUR/USD", "USD/JPY"
    
    # Data
    data_frequency: str = "1min"
    start_date: str = "2020-01-01"
    end_date: str = None
    lookback_window: int = 100
    
    # Features
    profit_target_pips: int = 20
    stop_loss_pips: int = 10
    max_holding_bars: int = 20
    
    # ML
    cv_splits: int = 5
    cv_embargo: float = 0.01
    model_types: List[str] = None
    model_params: Dict[str, Dict] = None
    
    # Volatility
    garch_models: List[str] = None
    
    # Backtest
    initial_cash: float = 100000.0
    commission_per_lot: float = 7.0
    slippage_pips: float = 0.5
    max_position_lots: float = 10.0
    
    # Risk (pair-specific)
    max_daily_loss_pct: float = 0.03
    max_drawdown_pct: float = 0.15
    
    # Output
    output_dir: str = "output"
    save_models: bool = True
    save_predictions: bool = True
    
    def __post_init__(self):
        if self.model_types is None:
            self.model_types = ["lgb"]
        if self.garch_models is None:
            self.garch_models = ["GARCH"]
        if self.model_params is None:
            self.model_params = {}


class PairPipeline:
    """Independent pipeline for a single currency pair."""
    
    def __init__(self, config: PairConfig):
        self.config = config
        self.symbol = config.symbol
        self.symbol_clean = config.symbol.replace("/", "")
        
        # Output directory
        self.output_dir = Path(config.output_dir) / self.symbol_clean
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Results
        self.data = None
        self.features = None
        self.vol_models = {}
        self.regime_model = None
        self.ml_model = None
        self.ensemble = None
        self.backtest_results = {}
        self.performance = {}
    
    def run(self) -> Dict:
        """Run complete pipeline for this pair."""
        print(f"\n{'='*60}")
        print(f"PIPELINE: {self.symbol}")
        print(f"{'='*60}")
        
        # 1. Load Data
        print(f"\n[1/7] Loading data for {self.symbol}...")
        self._load_data()
        
        # 2. Feature Engineering
        print(f"\n[2/7] Building features...")
        self._build_features()
        
        # 3. Volatility Modeling
        print(f"\n[3/7] Fitting volatility models...")
        self._fit_volatility()
        
        # 4. Regime Detection
        print(f"\n[4/7] Detecting regimes...")
        self._detect_regimes()
        
        # 5. ML Training
        print(f"\n[5/7] Training ML models...")
        self._train_ml()
        
        # 6. Backtesting
        print(f"\n[6/7] Running backtest...")
        self._run_backtest()
        
        # 7. Save Results
        print(f"\n[7/7] Saving results...")
        self._save_results()
        
        print(f"\n✅ {self.symbol} pipeline complete!")
        return self.performance
    
    def _load_data(self):
        """Load or ingest data for this pair."""
        # Try loading existing processed data first
        data = load_processed_data(
            self.output_dir.parent / "data",
            symbols=[self.symbol],
            start=self.config.start_date,
            end=self.config.end_date
        )
        
        if self.symbol in data and len(data[self.symbol]) > 1000:
            self.data = data[self.symbol]
            print(f"  Loaded {len(self.data)} bars from cache")
            return
        
        # Ingest from HistData
        data_config = DataConfig(
            source="histdata",
            root_path="/Users/gauravpatkotwar/Desktop",
            symbols=[self.symbol_clean],
            frequency=self.config.data_frequency,
            start_date=self.config.start_date,
            end_date=self.config.end_date,
            output_dir=str(self.output_dir.parent / "data")
        )
        
        ingester = HistDataIngester(data_config)
        all_data = ingester.ingest()
        
        if self.symbol in all_data:
            self.data = all_data[self.symbol]
        else:
            raise ValueError(f"No data found for {self.symbol}")
        
        print(f"  Ingested {len(self.data)} bars")
    
    def _build_features(self):
        """Build features with pair-specific parameters."""
        pip_size = 0.01 if "JPY" in self.symbol else 0.0001
        
        fe_config = {
            "profit_target": self.config.profit_target_pips * pip_size,
            "stop_loss": self.config.stop_loss_pips * pip_size,
            "max_holding": self.config.max_holding_bars
        }
        
        fe = AdvancedFeatureEngine(fe_config)
        self.features = fe.build_features(self.data, self.symbol)
        
        print(f"  Generated {len(self.features.columns)} features")
        print(f"  Label distribution: {self.features['tb_label'].value_counts().to_dict()}")
    
    def _fit_volatility(self):
        """Fit GARCH models for volatility forecasting."""
        returns = self.data["close"].pct_change().dropna().values * 100
        
        for model_type in self.config.garch_models:
            try:
                garch = GARCHModel(GARCHConfig(model_type=model_type, distribution="studentst"))
                garch.fit(returns)
                self.vol_models[model_type] = garch
                print(f"  {model_type}: fitted")
            except Exception as e:
                print(f"  {model_type}: failed - {e}")
        
        # Realized volatility
        rv = RealizedVolatility.realized_variance(returns / 100, "daily")
        bv = RealizedVolatility.bipower_variation(returns / 100, "daily")
        print(f"  RV: {rv:.6f}, BV: {bv:.6f}")
    
    def _detect_regimes(self):
        """Fit Markov regime switching model."""
        try:
            returns = self.data["close"].pct_change().dropna().values / 100
            regime = RegimeModel(n_regimes=2, order=1)
            regime.fit(returns)
            self.regime_model = regime
            probs = regime.predict_regimes()
            params = regime.get_regime_params()
            print(f"  Regimes detected: {params}")
        except Exception as e:
            print(f"  Regime model failed: {e}")
    
    def _train_ml(self):
        """Train ML models with purged CV."""
        feat_df = self.features
        feature_cols = [c for c in feat_df.columns if not c.startswith("tb_")]
        X = feat_df[feature_cols].fillna(0).values
        y = feat_df["tb_label"].values
        
        # Remove unlabeled
        mask = y != 0
        X, y = X[mask], y[mask]
        
        # Shift for prediction (predict next period)
        y = np.roll(y, -1)
        X = X[:-1]
        y = y[:-1]
        
        # Map labels from [-1, 1] to [0, 1, 2]
        y = y + 1
        
        print(f"  Samples: {len(X)}, Features: {X.shape[1]}")
        print(f"  Class distribution: {np.bincount(y)}")
        
        # ML Pipeline
        pipeline = MLPipeline(
            cv=PurgedKFoldCV(n_splits=self.config.cv_splits, pct_embargo=self.config.cv_embargo),
            model_dir=self.output_dir / "models"
        )
        
        for mt in self.config.model_types:
            params = self.config.model_params.get(mt, {
                "learning_rate": 0.05,
                "n_estimators": 300,
                "early_stopping_rounds": 30
            })
            try:
                pipeline.add_model(mt, mt, params)
            except Exception as e:
                print(f"  {mt}: not available - {e}")
        
        # Run CV
        cv_results = pipeline.run_cv(X, y, feature_cols)
        
        # Train best
        self.ml_model = pipeline.train_best(X, y, feature_cols)
        
        # Ensemble
        self.ensemble = pipeline.train_ensemble(X, y, feature_cols, top_k=min(3, len(pipeline.models)))
        
        # Evaluate
        y_pred = self.ml_model.predict(X[-500:])
        y_proba = self.ml_model.predict_proba(X[-500:])
        metrics = evaluate_model(y[-500:], y_pred, y_proba)
        print(f"  Best ({self.ml_model.config.name}): {metrics}")
        
        self.ml_pipeline = pipeline
    
    def _run_backtest(self):
        """Run event-driven backtest with ML signals."""
        df = self.data
        model = self.ml_model
        
        # Generate signals
        feat_df = self.features
        feature_cols = [c for c in feat_df.columns if not c.startswith("tb_")]
        X = feat_df[feature_cols].fillna(0).values
        
        y_proba = model.predict_proba(X)
        y_pred = np.argmax(y_proba, axis=1) - 1  # Convert back to [-1, 0, 1]
        
        # Align with price data
        signals = pd.Series(y_pred, index=df.index[:len(y_pred)])
        
        # Backtest engine
        engine = BacktestEngine(
            initial_cash=self.config.initial_cash,
            slippage_model=FixedSlippage(self.config.slippage_pips),
            commission_model=PerLotCommission(self.config.commission_per_lot)
        )
        
        engine.add_data(self.symbol, df)
        
        # Signal strategy
        from core.event_engine import Strategy
        
        class SignalStrategy(Strategy):
            def __init__(self, symbol, signals, max_pos_lots):
                super().__init__("signal_strategy", [symbol])
                self.symbol = symbol
                self.signals = signals
                self.max_pos_lots = max_pos_lots
            
            def on_bar(self, event):
                sym = event.payload["symbol"]
                idx = event.timestamp
                if idx in self.signals.index:
                    signal = self.signals.loc[idx]
                    if signal != 0:
                        order = Order(
                            symbol=sym,
                            side=OrderSide.BUY if signal > 0 else OrderSide.SELL,
                            order_type=OrderType.MARKET,
                            quantity=self.max_pos_lots * 100000
                        )
                        self.place_order(order)
            
            def on_tick(self, event): pass
            def on_fill(self, event): pass
            def on_signal(self, event): pass
        
        strategy = SignalStrategy(self.symbol, signals, self.config.max_position_lots)
        engine.add_strategy(strategy)
        
        engine.run()
        results = engine.get_results()
        
        self.backtest_results[self.symbol] = results
        print(f"  Return: {results['total_return']:.2f}%, Sharpe: {results['sharpe']:.2f}, "
              f"MaxDD: {results['max_drawdown']:.2f}%, Trades: {results['total_trades']}")
    
    def _save_results(self):
        """Save all results for this pair."""
        # Performance summary
        results = self.backtest_results.get(self.symbol, {})
        equity = results.get("equity_curve", pd.DataFrame())
        returns = equity["equity"].pct_change().dropna() if len(equity) > 0 else pd.Series()
        
        self.performance = {
            "symbol": self.symbol,
            "timestamp": datetime.now().isoformat(),
            "config": asdict(self.config),
            "data_stats": {
                "n_bars": len(self.data),
                "date_range": [str(self.data["datetime"].min()), str(self.data["datetime"].max())],
                "features": len(self.features.columns) if self.features is not None else 0
            },
            "volatility": {
                f"{k}_fitted": v is not None for k, v in self.vol_models.items()
            },
            "regime_model": self.regime_model is not None,
            "ml_model": self.ml_model.config.name if self.ml_model else None,
            "ensemble": self.ensemble is not None,
            "backtest": {
                "total_return": results.get("total_return", 0),
                "sharpe": results.get("sharpe", 0),
                "sortino": results.get("sortino", 0),
                "max_drawdown": results.get("max_drawdown", 0),
                "win_rate": results.get("win_rate", 0),
                "profit_factor": results.get("profit_factor", 0),
                "n_trades": results.get("total_trades", 0)
            }
        }
        
        # Save performance JSON
        with open(self.output_dir / "performance.json", "w") as f:
            json.dump(self.performance, f, indent=2, default=str)
        
        # Save equity curve
        if len(equity) > 0:
            equity.to_csv(self.output_dir / "equity_curve.csv")
        
        # Save trades
        trades = results.get("trades", pd.DataFrame())
        if len(trades) > 0:
            trades.to_csv(self.output_dir / "trades.csv", index=False)
        
        print(f"  Results saved to {self.output_dir}")


def run_pair(symbol: str, config_path: str = None, **kwargs) -> Dict:
    """Run pipeline for a single pair."""
    if config_path and Path(config_path).exists():
        with open(config_path) as f:
            config_dict = yaml.safe_load(f)
        config = PairConfig(**config_dict)
    else:
        config = PairConfig(symbol=symbol, **kwargs)
    
    pipeline = PairPipeline(config)
    return pipeline.run()


def run_all_pairs(symbols: List[str], config_dir: str = "configs", max_workers: int = 4) -> Dict:
    """Run pipelines for all pairs in parallel."""
    results = {}
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for symbol in symbols:
            config_path = Path(config_dir) / f"{symbol.replace('/', '')}.yaml"
            if config_path.exists():
                futures[executor.submit(run_pair, symbol, str(config_path))] = symbol
            else:
                futures[executor.submit(run_pair, symbol)] = symbol
        
        for future in as_completed(futures):
            symbol = futures[future]
            try:
                result = future.result()
                results[symbol] = result
                print(f"\n✅ {symbol} completed")
            except Exception as e:
                print(f"\n❌ {symbol} failed: {e}")
                results[symbol] = {"error": str(e)}
    
    return results


def create_default_configs(symbols: List[str], output_dir: str = "configs"):
    """Create default YAML configs for each pair."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Pair-specific defaults
    pair_defaults = {
        "EUR/USD": {"profit_target_pips": 20, "stop_loss_pips": 10, "commission_per_lot": 7.0, "slippage_pips": 0.5},
        "GBP/USD": {"profit_target_pips": 25, "stop_loss_pips": 12, "commission_per_lot": 7.0, "slippage_pips": 0.5},
        "USD/JPY": {"profit_target_pips": 25, "stop_loss_pips": 12, "commission_per_lot": 7.0, "slippage_pips": 0.8},
        "AUD/USD": {"profit_target_pips": 20, "stop_loss_pips": 10, "commission_per_lot": 8.0, "slippage_pips": 0.6},
        "USD/CAD": {"profit_target_pips": 20, "stop_loss_pips": 10, "commission_per_lot": 8.0, "slippage_pips": 0.6},
        "USD/CHF": {"profit_target_pips": 20, "stop_loss_pips": 10, "commission_per_lot": 8.0, "slippage_pips": 0.6},
        "NZD/USD": {"profit_target_pips": 20, "stop_loss_pips": 10, "commission_per_lot": 8.0, "slippage_pips": 0.7},
        "EUR/GBP": {"profit_target_pips": 15, "stop_loss_pips": 8, "commission_per_lot": 8.0, "slippage_pips": 0.6},
    }
    
    for symbol in symbols:
        defaults = pair_defaults.get(symbol, {})
        config = PairConfig(symbol=symbol, **defaults)
        
        # Convert to dict and save
        config_dict = asdict(config)
        # Remove None values for cleaner YAML
        config_dict = {k: v for k, v in config_dict.items() if v is not None}
        
        output_path = Path(output_dir) / f"{symbol.replace('/', '')}.yaml"
        with open(output_path, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)
        
        print(f"Created {output_path}")


# CLI
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Per-Pair FX Trading Pipeline")
    parser.add_argument("--symbol", type=str, help="Single symbol to run (e.g., EUR/USD)")
    parser.add_argument("--all", action="store_true", help="Run all pairs in parallel")
    parser.add_argument("--symbols", nargs="+", help="List of symbols to run")
    parser.add_argument("--config", type=str, help="Config YAML file")
    parser.add_argument("--config-dir", type=str, default="configs", help="Config directory")
    parser.add_argument("--create-configs", action="store_true", help="Create default configs")
    parser.add_argument("--workers", type=int, default=4, help="Max parallel workers")
    parser.add_argument("--output", type=str, default="output", help="Output directory")
    
    args = parser.parse_args()
    
    if args.create_configs:
        symbols = args.symbols or ["EUR/USD", "GBP/USD", "USD/JPY", "AUD/USD", "USD/CAD", "USD/CHF", "NZD/USD", "EUR/GBP"]
        create_default_configs(symbols, args.config_dir)
    
    elif args.all or args.symbols:
        symbols = args.symbols or ["EUR/USD", "GBP/USD", "USD/JPY", "AUD/USD", "USD/CAD"]
        results = run_all_pairs(symbols, args.config_dir, args.workers)
        
        # Summary
        print("\n" + "="*60)
        print("SUMMARY")
        print("="*60)
        for symbol, result in results.items():
            if "error" in result:
                print(f"  {symbol}: FAILED - {result['error']}")
            else:
                bt = result.get("backtest", {})
                print(f"  {symbol}: Return={bt.get('total_return', 0):.2f}%, "
                      f"Sharpe={bt.get('sharpe', 0):.2f}, "
                      f"MaxDD={bt.get('max_drawdown', 0):.2f}%")
    
    elif args.symbol:
        run_pair(args.symbol, args.config, output_dir=args.output)
    
    else:
        parser.print_help()