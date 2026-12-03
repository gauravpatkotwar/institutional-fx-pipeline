# Institutional FX Trading Pipeline

A production-grade, institutional-quality algorithmic trading system for foreign exchange markets built with modern quantitative finance best practices.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    INSTITUTIONAL FX TRADING PIPELINE                        │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐    ┌──────────────────┐    ┌────────────────────────┐    │
│  │ DATA LAYER   │───▶│ FEATURE ENGINE   │───▶│ MODEL LAYER            │    │
│  │              │    │                  │    │                        │    │
│  │ • HistData   │    │ • Fractional Diff│    │ • GARCH/EGARCH/GJR     │    │
│  │ • Dukascopy  │    │ • Triple Barrier │    │ • Markov Regimes       │    │
│  │ • OANDA API  │    │ • Microstructure │    │ • Kalman Filters       │    │
│  │ • Crypto     │    │ • Entropy/Info   │    │ • Realized Vol         │    │
│  │ • Validation │    │ • Structural Brk │    │ • Ensemble Forecasting │    │
│  └──────────────┘    └──────────────────┘    └───────────┬────────────┘    │
│                                                          │                 │
│  ┌──────────────┐    ┌──────────────────┐               │                 │
│  │ EXECUTION    │◀───│ PORTFOLIO OPT    │◀──────────────┘                 │
│  │              │    │                  │                                 │
│  │ • Event-Driven│   │ • HRP/ERC        │                                 │
│  │ • Slippage   │    │ • CVaR/Mean-CVaR │                                 │
│  │ • Commission │    │ • Black-Litterman│                                 │
│  │ • Latency    │    │ • Risk Budgeting │                                 │
│  │ • Risk Checks│    │ • Stress Testing │                                 │
│  └──────┬───────┘    └──────────────────┘                                 │
│         │                                                                 │
│  ┌──────▼───────┐    ┌──────────────────┐    ┌────────────────────────┐  │
│  │ BACKTEST     │    │ REINFORCEMENT    │    │ ANALYTICS              │  │
│  │              │    │ LEARNING         │    │                        │  │
│  │ • Identical  │    │ • PPO/SAC        │    │ • QuantStats           │  │
│  │   Code Path  │    │ • Custom Env     │    │ • Attribution          │  │
│  │ • Purged CV  │    │ • Domain Rand    │    │ • Tear Sheets          │  │
│  │ • Walk-Forward│   │ • Multi-Asset    │    │ • Regime Analysis      │  │
│  └──────────────┘    └──────────────────┘    └────────────────────────┘  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Key Components

### 1. Data Ingestion (`data/ingestion.py`)
- **HistData**: Tick CSV → 1-min OHLCV bars with bid/ask
- **OANDA API**: Live/historical institutional data
- **Validation**: Gap detection, outlier removal, OHLC consistency
- **Storage**: Partitioned Parquet by symbol/year

### 2. Advanced Features (`features/advanced_features.py`)
- **Fractional Differentiation**: Stationarity without memory loss (Lopez de Prado)
- **Triple-Barrier Labeling**: Meta-labeling with profit/stop/vertical barriers
- **Purged K-Fold CV**: No data leakage in time series
- **Microstructure**: OFI, Kyle's Lambda, spread dynamics
- **Entropy**: Shannon, Permutation entropy
- **Structural Breaks**: CUSUM, Chow tests

### 3. Volatility & Regime Models (`models/volatility_regime.py`)
- **GARCH Family**: GARCH, EGARCH, GJR-GARCH, TGARCH, FIGARCH
- **Distributions**: Normal, Student-t, Skewed-t
- **Realized Volatility**: RV, BV, TSRV, Kernel RV
- **Markov Switching**: Regime detection (volatility/bull-bear)
- **Kalman Filter**: Dynamic hedge ratios, trend tracking
- **Ensemble Forecasting**: Model averaging

### 4. ML Pipeline (`models/ml_pipeline.py`)
- **Models**: LightGBM, XGBoost, CatBoost, Ensembles
- **Validation**: Purged K-Fold, Embargo, Combinatorial CV
- **Features**: SHAP importance, calibration, versioning
- **Registry**: Model versioning, metadata, lineage

### 5. Portfolio Optimization (`portfolio/optimization.py`)
- **HRP**: Hierarchical Risk Parity (no matrix inversion)
- **Risk Parity/ERC**: Equal risk contribution
- **Mean-Variance**: Max Sharpe, min variance, target return
- **CVaR**: Conditional Value-at-Risk optimization
- **Black-Litterman**: Views + equilibrium
- **Risk Management**: VaR, CVaR, stress testing, rebalancing

### 6. RL Trading (`rl/trading_env.py`)
- **Environment**: Gymnasium-compatible, realistic execution
- **Costs**: Slippage, commission, spread, latency
- **Risk**: Position limits, drawdown controls, margin
- **Rewards**: Sharpe, Sortino, Calmar, PnL, log-return
- **Domain Randomization**: Robustness to cost variations
- **Algorithms**: PPO, SAC, DDPG via Stable-Baselines3

### 7. Event-Driven Backtest (`core/event_engine.py`)
- **Engine**: Tick/bar event processing, order book simulation
- **Execution**: Market/limit/stop orders, TIF, partial fills
- **Costs**: Configurable slippage & commission models
- **Portfolio**: Real-time PnL, margin, risk monitoring
- **Strategies**: Signal-based, ML-driven, RL agents
- **Identical Code Path**: Backtest = Live

## Installation

```bash
cd institutional
pip install -r requirements.txt
```

## Quick Start

```python
from institutional.pipeline import InstitutionalPipeline, PipelineConfig

# Configure
config = PipelineConfig(
    symbols=["EUR/USD", "GBP/USD", "USD/JPY", "AUD/USD", "USD/CAD"],
    data_frequency="1min",
    model_types=["lgb", "xgb", "cat"],
    portfolio_method="hrp",
    rl_episodes=100
)

# Run full pipeline
pipeline = InstitutionalPipeline(config)
results = pipeline.run(start_date="2022-01-01", end_date="2024-12-31")

# Access results
print(pipeline.performance)
print(pipeline.portfolio_weights)
```

## Synthetic Data Test

```python
from institutional.pipeline import run_quick_pipeline

# Runs with synthetic data (no external dependencies)
pipeline = run_quick_pipeline(["EUR/USD", "GBP/USD"], n_bars=10000)
```

## Configuration

All components use typed dataclass configurations:

```python
from institutional.data.ingestion import DataConfig
from institutional.features.advanced_features import AdvancedFeatureEngine
from institutional.models.volatility_regime import GARCHConfig
from institutional.models.ml_pipeline import ModelConfig, PurgedKFoldCV
from institutional.portfolio.optimization import PortfolioConfig
from institutional.rl.trading_env import TradingEnvConfig
from institutional.core.event_engine import BacktestEngine
```

## Institutional Best Practices Implemented

| Practice | Implementation |
|----------|----------------|
| **No Lookahead Bias** | Purged K-Fold CV, Triple-Barrier labeling |
| **Stationarity** | Fractional differentiation (optimal d) |
| **Regime Awareness** | Markov switching, structural break detection |
| **Realistic Execution** | Slippage models, commission, latency, partial fills |
| **Risk Management** | Drawdown limits, position limits, margin monitoring |
| **Robust Optimization** | HRP (no covariance inversion), CVaR (tail risk) |
| **Model Validation** | Out-of-sample, walk-forward, combinatorial purged CV |
| **Explainability** | SHAP values, feature importance, attribution |
| **Reproducibility** | Versioned models, config serialization, random seeds |
| **Scalability** | Polars for data, vectorized operations, partitioned storage |

## Directory Structure

```
institutional/
├── pipeline.py                 # Main orchestration
├── requirements.txt            # Dependencies
├── README.md                   # This file
├── core/
│   └── event_engine.py         # Event-driven backtest engine
├── data/
│   └── ingestion.py            # Multi-source data ingestion
├── features/
│   └── advanced_features.py    # mlfinlab-style feature engineering
├── models/
│   ├── volatility_regime.py    # GARCH, regimes, Kalman
│   └── ml_pipeline.py          # ML with purged CV
├── portfolio/
│   └── optimization.py         # HRP, CVaR, BL, risk parity
├── rl/
│   └── trading_env.py          # Gymnasium RL environment
└── output/                     # Results (created at runtime)
    ├── data/                   # Processed Parquet
    ├── models/                 # Versioned models
    └── reports/                # QuantStats HTML reports
```

## References

- **Advances in Financial Machine Learning** - Marcos Lopez de Prado (2018)
- **Machine Learning for Asset Managers** - Marcos Lopez de Prado (2020)
- **Quantitative Portfolio Theory** - Marcos Lopez de Prado (2023)
- **GARCH Models** - Engle (1982), Bollerslev (1986), Nelson (1991)
- **Hierarchical Risk Parity** - Lopez de Prado (2016)
- **Triple-Barrier Method** - Lopez de Prado (2018)
- **Purged K-Fold CV** - Lopez de Prado (2018)
- **Black-Litterman Model** - Black & Litterman (1992)
- **Risk Parity** - Maillard et al. (2010)

## License

Proprietary - Institutional Use Only