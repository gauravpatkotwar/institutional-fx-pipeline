"""
Institutional FX Trading Pipeline
==================================
Main orchestration script tying together:
1. Data Ingestion
2. Advanced Feature Engineering
3. Volatility & Regime Modeling
4. ML Pipeline (with purged CV)
5. Portfolio Optimization
6. RL Trading Environment
7. Backtesting (event-driven)
8. Performance Analytics
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Any
from datetime import datetime
import json
import warnings
warnings.filterwarnings("ignore")

# Import institutional modules
from data.ingestion import HistDataIngester, DataConfig, load_processed_data, DataValidator
from features.advanced_features import AdvancedFeatureEngine
from models.volatility_regime import (
    GARCHModel, GARCHConfig, RealizedVolatility, RegimeModel, 
    VolatilityForecaster, RiskMetrics, KalmanFilterModel
)
from models.ml_pipeline import MLPipeline, ModelConfig, PurgedKFoldCV, evaluate_model
from portfolio.optimization import (
    HRPOptimizer, RiskParityOptimizer, MeanVarianceOptimizer,
    BlackLittermanOptimizer, PortfolioConfig, PortfolioRiskManager, PortfolioAnalyzer
)
from rl.trading_env import FXTradingEnv, TradingEnvConfig, make_env
from core.event_engine import BacktestEngine, Order, OrderSide, OrderType, PerLotCommission, FixedSlippage


@dataclass
class PipelineConfig:
    """Master pipeline configuration."""
    # Data
    symbols: List[str] = None
    data_source: str = "histdata"
    data_frequency: str = "1min"
    lookback_window: int = 100
    
    # Features
    profit_target: float = 0.002
    stop_loss: float = 0.001
    max_holding: int = 20
    
    # ML
    cv_splits: int = 5
    cv_embargo: float = 0.01
    model_types: List[str] = None  # lgb, xgb, cat
    
    # Volatility
    garch_models: List[str] = None  # GARCH, EGARCH, GJRGARCH
    
    # Portfolio
    portfolio_method: str = "hrp"  # hrp, risk_parity, mv, cvar, black_litterman
    max_weight: float = 0.3
    
    # RL
    rl_episodes: int = 100
    rl_reward: str = "sharpe"
    
    # Backtest
    initial_cash: float = 100000.0
    commission_per_lot: float = 7.0
    slippage_pips: float = 0.5
    
    # Output
    output_dir: str = "institutional_output"
    save_models: bool = True
    save_predictions: bool = True


class InstitutionalPipeline:
    """Main institutional trading pipeline."""
    
    def __init__(self, config: PipelineConfig = None):
        self.config = config or PipelineConfig()
        self.config.symbols = self.config.symbols or ["EUR/USD", "GBP/USD", "USD/JPY", "AUD/USD", "USD/CAD"]
        self.config.model_types = self.config.model_types or ["lgb", "xgb", "cat"]
        self.config.garch_models = self.config.garch_models or ["GARCH", "EGARCH"]
        
        self.output_dir = Path(self.config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Results storage
        self.data = {}
        self.features = {}
        self.vol_models = {}
        self.regime_models = {}
        self.ml_models = {}
        self.portfolio_weights = {}
        self.backtest_results = {}
        self.performance = {}
    
    def run(self, start_date: str = None, end_date: str = None):
        """Run full pipeline."""
        print("=" * 60)
        print("INSTITUTIONAL FX TRADING PIPELINE")
        print("=" * 60)
        
        # 1. Data Ingestion
        print("\n[1/8] DATA INGESTION")
        self._ingest_data(start_date, end_date)
        
        # 2. Feature Engineering
        print("\n[2/8] FEATURE ENGINEERING")
        self._engineer_features()
        
        # 3. Volatility & Regime Modeling
        print("\n[3/8] VOLATILITY & REGIME MODELING")
        self._model_volatility_regimes()
        
        # 4. ML Pipeline
        print("\n[4/8] ML PIPELINE")
        self._run_ml_pipeline()
        
        # 5. Portfolio Optimization
        print("\n[5/8] PORTFOLIO OPTIMIZATION")
        self._optimize_portfolio()
        
        # 6. RL Training
        print("\n[6/8] RL TRAINING")
        self._train_rl()
        
        # 7. Backtesting
        print("\n[7/8] BACKTESTING")
        self._run_backtest()
        
        # 8. Performance Analytics
        print("\n[8/8] PERFORMANCE ANALYTICS")
        self._analyze_performance()
        
        # Save results
        self._save_results()
        
        print("\n" + "=" * 60)
        print("PIPELINE COMPLETE")
        print("=" * 60)
        
        return self.performance
    
    def _ingest_data(self, start_date: str, end_date: str):
        """Ingest historical data."""
        data_config = DataConfig(
            source=self.config.data_source,
            root_path="/Users/gauravpatkotwar/Desktop",
            symbols=[s.replace("/", "") for s in self.config.symbols],
            frequency=self.config.data_frequency,
            start_date=start_date or "2020-01-01",
            end_date=end_date,
            output_dir=self.output_dir / "data"
        )
        
        ingester = HistDataIngester(data_config)
        self.data = ingester.ingest()
        
        if not self.data:
            # Try loading existing
            self.data = load_processed_data(self.output_dir / "data", self.config.symbols)
        
        print(f"Loaded {len(self.data)} symbols")
        for sym, df in self.data.items():
            print(f"  {sym}: {len(df)} bars ({df['datetime'].min()} to {df['datetime'].max()})")
    
    def _engineer_features(self):
        """Build advanced features for each symbol."""
        fe = AdvancedFeatureEngine({
            "profit_target": self.config.profit_target,
            "stop_loss": self.config.stop_loss,
            "max_holding": self.config.max_holding
        })
        
        for symbol, df in self.data.items():
            print(f"  Building features for {symbol}...")
            feat = fe.build_features(df, symbol)
            self.features[symbol] = feat
            print(f"    Generated {len(feat.columns)} features")
            print(f"    Label distribution: {feat['tb_label'].value_counts().to_dict()}")
    
    def _model_volatility_regimes(self):
        """Fit volatility and regime models."""
        for symbol in self.config.symbols:
            if symbol not in self.data:
                continue
            
            print(f"  Modeling {symbol}...")
            df = self.data[symbol]
            returns = df["close"].pct_change().dropna().values * 100  # Scale for GARCH
            
            # GARCH models
            self.vol_models[symbol] = {}
            for model_type in self.config.garch_models:
                try:
                    garch = GARCHModel(GARCHConfig(model_type=model_type, distribution="studentst"))
                    garch.fit(returns)
                    self.vol_models[symbol][model_type] = garch
                    print(f"    {model_type}: fitted")
                except Exception as e:
                    print(f"    {model_type}: failed - {e}")
            
            # Realized volatility
            rv = RealizedVolatility.realized_variance(returns / 100, "daily")
            bv = RealizedVolatility.bipower_variation(returns / 100, "daily")
            print(f"    RV: {rv:.6f}, BV: {bv:.6f}")
            
            # Regime model
            try:
                regime = RegimeModel(n_regimes=2, order=1)
                regime.fit(returns / 100)
                self.regime_models[symbol] = regime
                probs = regime.predict_regimes()
                params = regime.get_regime_params()
                print(f"    Regimes: {params}")
            except Exception as e:
                print(f"    Regime model failed: {e}")
        
        # Volatility forecaster ensemble
        self.vol_forecaster = VolatilityForecaster()
        for symbol in self.config.symbols:
            if symbol in self.vol_models:
                for name, model in self.vol_models[symbol].items():
                    self.vol_forecaster.add_model(f"{symbol}_{name}", model)
    
    def _run_ml_pipeline(self):
        """Run ML training with purged CV."""
        for symbol in self.config.symbols:
            if symbol not in self.features:
                continue
            
            print(f"  Training ML for {symbol}...")
            feat_df = self.features[symbol]
            
            # Prepare data
            feature_cols = [c for c in feat_df.columns if not c.startswith("tb_")]
            X = feat_df[feature_cols].fillna(0).values
            y = feat_df["tb_label"].values
            
            # Remove unlabeled (vertical barrier = 0 with no return info)
            mask = y != 0
            X, y = X[mask], y[mask]
            
            # Shift y to avoid lookahead (predict next period)
            y = np.roll(y, -1)
            X = X[:-1]
            y = y[:-1]
            
            # Map labels from [-1, 1] to [0, 1, 2]
            y = y + 1
            
            print(f"    Samples: {len(X)}, Features: {X.shape[1]}")
            print(f"    Class distribution: {np.bincount(y)}")
            
            # ML Pipeline
            pipeline = MLPipeline(
                cv=PurgedKFoldCV(n_splits=self.config.cv_splits, pct_embargo=self.config.cv_embargo),
                model_dir=self.output_dir / "models" / symbol
            )
            
            for mt in self.config.model_types:
                try:
                    pipeline.add_model(mt, mt, {
                        "learning_rate": 0.05,
                        "n_estimators": 300,
                        "early_stopping_rounds": 30
                    })
                except Exception as e:
                    print(f"    {mt}: not available - {e}")
            
            # Run CV
            cv_results = pipeline.run_cv(X, y, feature_cols)
            
            # Train best
            best = pipeline.train_best(X, y, feature_cols)
            self.ml_models[symbol] = best
            
            # Ensemble
            ensemble = pipeline.train_ensemble(X, y, feature_cols, top_k=3)
            self.ml_models[f"{symbol}_ensemble"] = ensemble
            
            # Evaluate
            y_pred = best.predict(X[-500:])
            y_proba = best.predict_proba(X[-500:])
            metrics = evaluate_model(y[-500:], y_pred, y_proba)
            print(f"    Best ({best.config.name}): {metrics}")
    
    def _optimize_portfolio(self):
        """Optimize portfolio across symbols."""
        # Collect returns for all symbols
        returns_list = []
        for symbol in self.config.symbols:
            if symbol in self.data:
                df = self.data[symbol]
                ret = df.set_index("datetime")["close"].pct_change().dropna()
                returns_list.append(ret.rename(symbol))
        
        if len(returns_list) < 2:
            print("  Need at least 2 symbols for portfolio optimization")
            return
        
        returns_df = pd.concat(returns_list, axis=1).dropna()
        print(f"  Portfolio universe: {returns_df.columns.tolist()}")
        print(f"  Period: {returns_df.index[0]} to {returns_df.index[-1]}")
        
        # Optimize
        port_config = PortfolioConfig(
            method=self.config.portfolio_method,
            max_weight=self.config.max_weight,
            min_weight=0.0,
            long_only=True
        )
        
        if self.config.portfolio_method == "hrp":
            optimizer = HRPOptimizer(port_config)
        elif self.config.portfolio_method == "risk_parity":
            optimizer = RiskParityOptimizer(port_config)
        elif self.config.portfolio_method == "mv":
            optimizer = MeanVarianceOptimizer(port_config)
        elif self.config.portfolio_method == "cvar":
            optimizer = CVaROptimizer(port_config)
        elif self.config.portfolio_method == "black_litterman":
            optimizer = BlackLittermanOptimizer(port_config)
        else:
            optimizer = HRPOptimizer(port_config)
        
        try:
            weights = optimizer.optimize(returns_df)
            self.portfolio_weights = dict(zip(returns_df.columns, weights))
            print(f"  Optimal weights: {self.portfolio_weights}")
            
            # Risk metrics
            rm = PortfolioRiskManager()
            metrics = rm.compute_risk_metrics(returns_df, weights)
            print(f"  Portfolio metrics: Sharpe={metrics['sharpe_ratio']:.2f}, "
                  f"MaxDD={metrics['max_drawdown']*100:.1f}%, VaR95={metrics['var_95']*100:.2f}%")
            
            # Stress test
            stress = rm.stress_test(returns_df, weights)
            for name, res in stress.items():
                print(f"  Stress {name}: Return={res['total_return']:.1f}%, MaxDD={res['max_drawdown']:.1f}%")
            
        except Exception as e:
            print(f"  Portfolio optimization failed: {e}")
    
    def _train_rl(self):
        """Train RL agent."""
        try:
            from stable_baselines3 import PPO
            from stable_baselines3.common.vec_env import DummyVecEnv
            from stable_baselines3.common.callbacks import EvalCallback
        except ImportError:
            print("  stable-baselines3 not available for RL training")
            return
        
        # Prepare data for env
        env_data = {}
        for symbol in self.config.symbols:
            if symbol in self.data:
                env_data[symbol] = self.data[symbol]
        
        if not env_data:
            print("  No data for RL environment")
            return
        
        env_config = TradingEnvConfig(
            symbols=list(env_data.keys()),
            lookback_window=self.config.lookback_window,
            max_steps=1000,
            reward_function=self.config.rl_reward,
            randomize_spread=True,
            randomize_slippage=True
        )
        
        # Create vectorized env
        def make_env_fn():
            return make_env(env_data, env_config)
        
        vec_env = DummyVecEnv([make_env_fn])
        
        # Train PPO
        model = PPO(
            "MlpPolicy",
            vec_env,
            verbose=1,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
        )
        
        print(f"  Training PPO for {self.config.rl_episodes} episodes...")
        model.learn(total_timesteps=self.config.rl_episodes * 1000)
        
        # Save
        if self.config.save_models:
            model.save(self.output_dir / "models" / "rl_ppo")
        
        self.rl_model = model
        print("  RL training complete")
    
    def _run_backtest(self):
        """Run event-driven backtest."""
        print("  Running event-driven backtest...")
        
        # Use best ML model signals for backtest
        for symbol in self.config.symbols:
            if symbol not in self.ml_models or symbol not in self.data:
                continue
            
            print(f"  Backtesting {symbol}...")
            df = self.data[symbol]
            model = self.ml_models[symbol]
            
            # Generate signals
            feat_df = self.features[symbol]
            feature_cols = [c for c in feat_df.columns if not c.startswith("tb_")]
            X = feat_df[feature_cols].fillna(0).values
            
            # Predict
            y_proba = model.predict_proba(X)
            y_pred = np.argmax(y_proba, axis=1) - 1  # Convert back to [-1, 0, 1]
            
            # Align with price data
            # Simple strategy: long when pred=1, short when pred=-1
            signals = pd.Series(y_pred, index=df.index[:len(y_pred)])
            
            # Backtest engine
            engine = BacktestEngine(
                initial_cash=self.config.initial_cash,
                slippage_model=FixedSlippage(self.config.slippage_pips),
                commission_model=PerLotCommission(self.config.commission_per_lot)
            )
            
            # Add data
            engine.add_data(symbol, df)
            
            # Simple signal strategy
            class SignalStrategy:
                def __init__(self, signals):
                    self.signals = signals
                    self.positions = {}
                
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
                                quantity=10000
                            )
                            self.place_order(order)
                
                def on_tick(self, event): pass
                def on_fill(self, event): pass
                def on_signal(self, event): pass
            
            strategy = SignalStrategy(signals)
            engine.add_strategy(strategy)
            
            # Run
            engine.run()
            results = engine.get_results()
            
            self.backtest_results[symbol] = results
            print(f"    Return: {results['total_return']:.2f}%, Sharpe: {results['sharpe']:.2f}, "
                  f"MaxDD: {results['max_drawdown']:.2f}%, Trades: {results['total_trades']}")
    
    def _analyze_performance(self):
        """Comprehensive performance analysis."""
        for symbol, results in self.backtest_results.items():
            equity = results["equity_curve"]["equity"]
            returns = equity.pct_change().dropna()
            
            # QuantStats report
            try:
                import quantstats as qs
                qs.reports.full(returns, output=str(self.output_dir / f"report_{symbol.replace('/', '_')}.html"))
            except:
                pass
            
            self.performance[symbol] = {
                "total_return": results["total_return"],
                "sharpe": results["sharpe"],
                "sortino": results["sortino"],
                "max_drawdown": results["max_drawdown"],
                "win_rate": results["win_rate"],
                "profit_factor": results["profit_factor"],
                "n_trades": results["total_trades"]
            }
    
    def _save_results(self):
        """Save all results."""
        results = {
            "config": self.config.__dict__,
            "performance": self.performance,
            "portfolio_weights": self.portfolio_weights,
            "timestamp": datetime.now().isoformat()
        }
        
        with open(self.output_dir / "pipeline_results.json", "w") as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"\nResults saved to {self.output_dir}")


def run_quick_pipeline(symbols: List[str] = None, n_bars: int = 50000):
    """Quick pipeline run with synthetic data for testing."""
    # Generate synthetic data
    np.random.seed(42)
    
    if symbols is None:
        symbols = ["EUR/USD", "GBP/USD", "USD/JPY"]
    
    data = {}
    for sym in symbols:
        price = 1.0800 if "EUR" in sym or "GBP" in sym else 110.0 if "JPY" in sym else 0.75
        price = price + np.cumsum(np.random.randn(n_bars) * 0.0001)
        
        dates = pd.date_range("2022-01-01", periods=n_bars, freq="1min")
        df = pd.DataFrame({
            "datetime": dates,
            "open": price,
            "high": price + np.abs(np.random.randn(n_bars) * 0.00005),
            "low": price - np.abs(np.random.randn(n_bars) * 0.00005),
            "close": price,
            "volume": np.random.randint(100, 1000, n_bars),
            "bid_close": price - 0.00005,
            "ask_close": price + 0.00005,
            "pair": sym
        })
        data[sym] = df
    
    config = PipelineConfig(
        symbols=symbols,
        model_types=["lgb"],
        garch_models=["GARCH"],
        portfolio_method="hrp",
        rl_episodes=10,
        output_dir="quick_test_output"
    )
    
    pipeline = InstitutionalPipeline(config)
    pipeline.data = data
    pipeline.run()
    
    return pipeline


if __name__ == "__main__":
    # Quick test with synthetic data
    print("Running quick test pipeline...")
    pipeline = run_quick_pipeline(["EUR/USD", "GBP/USD"], 10000)
    
    print("\nFinal Performance:")
    for sym, perf in pipeline.performance.items():
        print(f"  {sym}: Return={perf['total_return']:.2f}%, Sharpe={perf['sharpe']:.2f}")
    
    print(f"\nPortfolio Weights: {pipeline.portfolio_weights}")