"""
Volatility & Regime Modeling
=============================
Institutional-grade volatility forecasting and regime detection:
- GARCH family (GARCH, EGARCH, GJR-GARCH, TGARCH)
- Realized volatility (RV, BV, TSRV)
- Markov Switching Models (regime detection)
- Kalman Filters (dynamic hedge ratios, trend tracking)
- RiskMetrics / EWMA
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
from abc import ABC, abstractmethod
import warnings
warnings.filterwarnings("ignore")

try:
    from arch import arch_model
    from arch.univariate import GARCH, EGARCH, FIGARCH
    from arch.univariate.distribution import Normal, StudentsT, SkewStudent
    HAS_ARCH = True
except ImportError as e:
    HAS_ARCH = False
    print(f"arch not available: {e}")

try:
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
    from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression
    HAS_MARKOV = True
except ImportError:
    HAS_MARKOV = False

try:
    from pykalman import KalmanFilter
    HAS_KALMAN = True
except ImportError:
    HAS_KALMAN = False


@dataclass
class GARCHConfig:
    """GARCH model configuration."""
    p: int = 1
    q: int = 1
    model_type: str = "GARCH"  # GARCH, EGARCH, FIGARCH, NGARCH
    distribution: str = "normal"  # normal, studentst, skewt
    mean_model: str = "constant"  # constant, AR, ARX
    volatility_forecast_horizon: int = 1


class VolatilityModel(ABC):
    """Base volatility model."""
    
    @abstractmethod
    def fit(self, returns: np.ndarray) -> "VolatilityModel":
        pass
    
    @abstractmethod
    def forecast(self, horizon: int = 1) -> np.ndarray:
        pass
    
    @abstractmethod
    def conditional_volatility(self) -> np.ndarray:
        pass


class GARCHModel(VolatilityModel):
    """GARCH family models using arch library."""
    
    def __init__(self, config: GARCHConfig = None):
        self.config = config or GARCHConfig()
        self.model_ = None
        self.result_ = None
        self.returns_ = None
    
    def fit(self, returns: np.ndarray) -> "GARCHModel":
        if not HAS_ARCH:
            raise ImportError("arch library required for GARCH models")
        
        self.returns_ = returns * 100  # Scale for numerical stability
        
        # Distribution - arch expects string names
        dist_map = {
            "normal": "normal",
            "studentst": "studentst",
            "skewt": "skewstudent"
        }
        dist = dist_map.get(self.config.distribution, "normal")
        
        # Model selection
        if self.config.model_type == "GARCH":
            self.model_ = arch_model(
                self.returns_,
                mean=self.config.mean_model,
                vol="GARCH",
                p=self.config.p,
                q=self.config.q,
                dist=dist
            )
        elif self.config.model_type == "EGARCH":
            self.model_ = arch_model(
                self.returns_,
                mean=self.config.mean_model,
                vol="EGARCH",
                p=self.config.p,
                q=self.config.q,
                dist=dist
            )
        elif self.config.model_type == "FIGARCH":
            self.model_ = arch_model(
                self.returns_,
                mean=self.config.mean_model,
                vol="FIGARCH",
                p=self.config.p,
                q=self.config.q,
                dist=dist
            )
        elif self.config.model_type == "NGARCH":
            # NGARCH (Nonlinear GARCH) - similar to GJR-GARCH
            self.model_ = arch_model(
                self.returns_,
                mean=self.config.mean_model,
                vol="GARCH",
                p=self.config.p,
                q=self.config.q,
                o=1,  # asymmetry term
                dist=dist
            )
        else:
            raise ValueError(f"Unknown model type: {self.config.model_type}. Supported: GARCH, EGARCH, FIGARCH, NGARCH")
        
        self.result_ = self.model_.fit(update_freq=0, show_warning=False)
        return self
    
    def forecast(self, horizon: int = 1) -> np.ndarray:
        if self.result_ is None:
            raise ValueError("Model not fitted")
        
        forecast = self.result_.forecast(horizon=horizon)
        return np.sqrt(forecast.variance.values[-1, :]) / 100  # Annualized vol
    
    def conditional_volatility(self) -> np.ndarray:
        if self.result_ is None:
            raise ValueError("Model not fitted")
        return self.result_.conditional_volatility / 100
    
    def summary(self) -> str:
        if self.result_ is None:
            return "Not fitted"
        return str(self.result_.summary())
    
    def params(self) -> Dict:
        if self.result_ is None:
            return {}
        return self.result_.params.to_dict()


class RealizedVolatility:
    """
    Realized volatility estimators:
    - RV: Realized Variance
    - BV: Bipower Variation (robust to jumps)
    - TSRV: Two-Scale Realized Volatility (noise-robust)
    - RV_Kernel: Kernel-based RV
    """
    
    @staticmethod
    def realized_variance(returns: np.ndarray, scale: str = "daily") -> float:
        """Sum of squared returns."""
        rv = np.sum(returns ** 2)
        if scale == "annual":
            rv *= 252
        return rv
    
    @staticmethod
    def bipower_variation(returns: np.ndarray, scale: str = "daily") -> float:
        """Bipower variation - robust to jumps."""
        abs_ret = np.abs(returns)
        mu1 = np.sqrt(2 / np.pi)
        bv = (np.pi / 2) * np.sum(abs_ret[:-1] * abs_ret[1:]) / (mu1 ** 2)
        if scale == "annual":
            bv *= 252
        return bv
    
    @staticmethod
    def tripower_variation(returns: np.ndarray, scale: str = "daily") -> float:
        """Tripower variation - more robust."""
        abs_ret = np.abs(returns) ** (2/3)
        mu_23 = 2 ** (1/3) * np.sqrt(np.pi) / (2 * np.sqrt(np.pi))  # Approximate
        tv = (np.sum(abs_ret[:-2] * abs_ret[1:-1] * abs_ret[2:])) / (mu_23 ** 3)
        if scale == "annual":
            tv *= 252
        return tv
    
    @staticmethod
    def two_scale_rv(returns: np.ndarray, K: int = None, scale: str = "daily") -> float:
        """Two-Scale Realized Volatility (Zhang et al., 2005)."""
        n = len(returns)
        if K is None:
            K = int(np.sqrt(n))
        
        # Average RV at slow frequency
        rv_slow = 0
        for i in range(K):
            sub_sample = returns[i::K]
            rv_slow += np.sum(sub_sample ** 2)
        rv_slow /= K
        
        # RV at fast frequency
        rv_fast = np.sum(returns ** 2)
        
        # TSRV
        tsrv = rv_slow - (rv_fast / K) * (n - 1) / n
        tsrv = max(tsrv, 0)
        
        if scale == "annual":
            tsrv *= 252
        return tsrv
    
    @staticmethod
    def realized_kernel(returns: np.ndarray, kernel: str = "bartlett", H: int = None, scale: str = "daily") -> float:
        """Kernel-based realized volatility (Barndorff-Nielsen et al., 2008)."""
        n = len(returns)
        if H is None:
            H = int(np.sqrt(n))
        
        # Autocovariances
        gamma = np.zeros(H + 1)
        for h in range(H + 1):
            gamma[h] = np.sum(returns[:-h] * returns[h:]) if h > 0 else np.sum(returns ** 2)
        
        # Kernel weights
        if kernel == "bartlett":
            weights = 1 - np.arange(H + 1) / (H + 1)
        elif kernel == "parzen":
            weights = np.ones(H + 1)
            for h in range(1, H + 1):
                x = h / (H + 1)
                if x <= 0.5:
                    weights[h] = 1 - 6 * x**2 + 6 * x**3
                else:
                    weights[h] = 2 * (1 - x)**3
        else:
            weights = np.ones(H + 1)
        
        rk = gamma[0] + 2 * np.sum(weights[1:] * gamma[1:])
        if scale == "annual":
            rk *= 252
        return max(rk, 0)


class RegimeModel:
    """
    Markov Switching Models for regime detection:
    - Markov Regression (MS-AR)
    - Markov Autoregression
    - Detects: High/Low volatility regimes, Bull/Bear markets
    """
    
    def __init__(self, n_regimes: int = 2, order: int = 1, switching_variance: bool = True):
        self.n_regimes = n_regimes
        self.order = order
        self.switching_variance = switching_variance
        self.model_ = None
        self.result_ = None
    
    def fit(self, returns: np.ndarray, exog: np.ndarray = None) -> "RegimeModel":
        if not HAS_MARKOV:
            raise ImportError("statsmodels required for Markov switching models")
        
        # Use MarkovAutoregression for AR with switching variance
        # Note: statsmodels MarkovAutoregression includes intercept by default
        self.model_ = MarkovAutoregression(
            returns * 100,  # Scale
            k_regimes=self.n_regimes,
            order=self.order,
            switching_variance=self.switching_variance,
            switching_ar=False
        )
        
        self.result_ = self.model_.fit(em_iter=10, search_reps=20)
        return self
    
    def predict_regimes(self) -> np.ndarray:
        """Get smoothed regime probabilities."""
        if self.result_ is None:
            raise ValueError("Model not fitted")
        return self.result_.smoothed_marginal_probabilities
    
    def get_regime_params(self) -> Dict:
        """Get parameters for each regime."""
        if self.result_ is None:
            raise ValueError("Model not fitted")
        
        params = self.result_.params
        # Parameter order for MarkovAutoregression with switching_variance=True, switching_ar=False:
        # [regime0_const, regime1_const, shared_ar, regime0_sigma2, regime1_sigma2, p00, p11]
        regimes = {}
        if len(params) >= 7:
            regimes["regime_0"] = {
                "mean": float(params[0]) / 100,
                "variance": float(params[3]) / 10000,
                "persistence": float(params[5])
            }
            regimes["regime_1"] = {
                "mean": float(params[1]) / 100,
                "variance": float(params[4]) / 10000,
                "persistence": float(params[6])
            }
        return regimes
    
    def expected_duration(self) -> Dict[int, float]:
        """Expected duration in each regime."""
        if self.result_ is None:
            raise ValueError("Model not fitted")
        
        params = self.result_.params
        durations = {}
        if len(params) >= 7:
            for i in range(self.n_regimes):
                p_ii = float(params[5 + i])
                durations[i] = 1 / (1 - p_ii) if p_ii < 1 else np.inf
        return durations


class KalmanFilterModel:
    """
    Kalman Filter for:
    - Dynamic hedge ratios (pair trading)
    - Trend tracking with time-varying parameters
    - State-space models for FX
    """
    
    def __init__(
        self,
        transition_matrix: np.ndarray = None,
        observation_matrix: np.ndarray = None,
        transition_cov: float = 0.01,
        observation_cov: float = 0.1,
        initial_state: np.ndarray = None,
        initial_cov: np.ndarray = None
    ):
        self.transition_matrix = transition_matrix
        self.observation_matrix = observation_matrix
        self.transition_cov = transition_cov
        self.observation_cov = observation_cov
        self.initial_state = initial_state
        self.initial_cov = initial_cov
        self.kf_ = None
        self.filtered_state_ = None
        self.filtered_cov_ = None
    
    def build(self, n_dim_state: int, n_dim_obs: int):
        """Build default Kalman filter for dynamic regression."""
        if not HAS_KALMAN:
            raise ImportError("pykalman required for Kalman filter")
        
        # Default: random walk for state (e.g., hedge ratio)
        if self.transition_matrix is None:
            self.transition_matrix = np.eye(n_dim_state)
        
        if self.observation_matrix is None:
            # For dynamic regression y = x * beta, obs matrix is x
            self.observation_matrix = np.zeros((1, n_dim_state))
            self.observation_matrix[0, 0] = 1.0
        
        self.kf_ = KalmanFilter(
            transition_matrices=self.transition_matrix,
            observation_matrices=self.observation_matrix,
            transition_covariance=self.transition_cov * np.eye(n_dim_state),
            observation_covariance=self.observation_cov,
            initial_state_mean=self.initial_state if self.initial_state is not None else np.zeros(n_dim_state),
            initial_state_covariance=self.initial_cov if self.initial_cov is not None else np.eye(n_dim_state)
        )
        return self
    
    def filter(self, observations: np.ndarray, observation_matrices: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
        """Run Kalman filter."""
        if self.kf_ is None:
            self.build(n_dim_state=2, n_dim_obs=1)
        
        # Use EM to learn parameters if not provided
        if observation_matrices is not None:
            # Update observation matrices dynamically
            self.kf_.observation_matrices = observation_matrices
        
        filtered_state, filtered_cov = self.kf_.filter(observations)
        self.filtered_state_ = filtered_state
        self.filtered_cov_ = filtered_cov
        return filtered_state, filtered_cov
    
    def smooth(self, observations: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Run Kalman smoother."""
        if self.kf_ is None:
            raise ValueError("Filter not built")
        smoothed_state, smoothed_cov = self.kf_.smooth(observations)
        return smoothed_state, smoothed_cov
    
    def get_dynamic_hedge_ratio(self, y: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Estimate time-varying hedge ratio for pair (y, x)."""
        # State: [alpha, beta] where y = alpha + beta * x
        n = len(y)
        
        # Build observation matrices for each time step
        obs_matrices = np.zeros((n, 1, 2))
        for i in range(n):
            obs_matrices[i, 0, 0] = 1.0  # alpha
            obs_matrices[i, 0, 1] = x[i]  # beta
        
        self.build(n_dim_state=2, n_dim_obs=1)
        self.kf_.observation_matrices = obs_matrices
        
        filtered_state, _ = self.filter(y)
        return filtered_state[:, 1]  # beta (hedge ratio)


class RiskMetrics:
    """RiskMetrics / EWMA volatility (J.P. Morgan methodology)."""
    
    def __init__(self, lambda_: float = 0.94):
        self.lambda_ = lambda_
        self.vol_ = None
    
    def fit(self, returns: np.ndarray) -> "RiskMetrics":
        """Compute EWMA volatility."""
        n = len(returns)
        vol = np.zeros(n)
        vol[0] = np.var(returns[:min(30, n)])  # Initial vol from first 30 obs
        
        for t in range(1, n):
            vol[t] = self.lambda_ * vol[t-1] + (1 - self.lambda_) * returns[t-1]**2
        
        self.vol_ = np.sqrt(vol)
        return self
    
    def forecast(self, horizon: int = 1) -> np.ndarray:
        if self.vol_ is None:
            raise ValueError("Not fitted")
        return np.full(horizon, self.vol_[-1])


class VolatilityForecaster:
    """
    Ensemble volatility forecaster combining multiple models.
    """
    
    def __init__(self, models: Dict[str, VolatilityModel] = None):
        self.models = models or {}
        self.weights = {}
    
    def add_model(self, name: str, model: VolatilityModel, weight: float = 1.0):
        self.models[name] = model
        self.weights[name] = weight
    
    def fit_all(self, returns: np.ndarray) -> "VolatilityForecaster":
        for name, model in self.models.items():
            try:
                model.fit(returns)
                print(f"  Fitted {name}")
            except Exception as e:
                print(f"  Failed to fit {name}: {e}")
        return self
    
    def forecast(self, horizon: int = 1) -> Dict[str, np.ndarray]:
        forecasts = {}
        for name, model in self.models.items():
            try:
                forecasts[name] = model.forecast(horizon)
            except Exception as e:
                print(f"  Forecast failed for {name}: {e}")
        return forecasts
    
    def ensemble_forecast(self, horizon: int = 1, method: str = "equal") -> np.ndarray:
        forecasts = self.forecast(horizon)
        if not forecasts:
            return np.array([])
        
        if method == "equal":
            return np.mean(list(forecasts.values()), axis=0)
        elif method == "weighted":
            total_w = sum(self.weights.get(k, 1) for k in forecasts)
            weighted = np.zeros(horizon)
            for name, fc in forecasts.items():
                weighted += fc * self.weights.get(name, 1) / total_w
            return weighted
        else:
            raise ValueError(f"Unknown method: {method}")


# Example usage and testing
if __name__ == "__main__":
    # Generate sample returns
    np.random.seed(42)
    n = 1000
    
    # Simulate GARCH-like returns
    returns = np.zeros(n)
    vol = np.zeros(n)
    vol[0] = 0.01
    
    for t in range(1, n):
        vol[t] = np.sqrt(0.1 * 0.0001 + 0.85 * vol[t-1]**2 + 0.1 * returns[t-1]**2)
        returns[t] = np.random.randn() * vol[t]
    
    print("Testing GARCH...")
    garch = GARCHModel(GARCHConfig(model_type="GARCH", distribution="normal"))
    garch.fit(returns)
    print(f"  Conditional vol (last 5): {garch.conditional_volatility()[-5:]}")
    print(f"  Forecast: {garch.forecast(5)}")
    
    print("\nTesting EGARCH...")
    egarch = GARCHModel(GARCHConfig(model_type="EGARCH", distribution="studentst"))
    egarch.fit(returns)
    print(f"  Forecast: {egarch.forecast(5)}")
    
    print("\nTesting Realized Volatility...")
    rv = RealizedVolatility.realized_variance(returns, "daily")
    bv = RealizedVolatility.bipower_variation(returns, "daily")
    tsrv = RealizedVolatility.two_scale_rv(returns)
    print(f"  RV: {rv:.6f}, BV: {bv:.6f}, TSRV: {tsrv:.6f}")
    
    print("\nTesting Regime Model...")
    if HAS_MARKOV:
        regime = RegimeModel(n_regimes=2, order=1)
        regime.fit(returns)
        probs = regime.predict_regimes()
        print(f"  Regime probs shape: {probs.shape}")
        print(f"  Regime params: {regime.get_regime_params()}")
        print(f"  Expected durations: {regime.expected_duration()}")
    
    print("\nTesting Kalman Filter...")
    if HAS_KALMAN:
        # Simulate pair with time-varying hedge ratio
        t = np.arange(100)
        true_beta = 0.5 + 0.3 * np.sin(t * 0.1)
        x = np.cumsum(np.random.randn(100) * 0.01)
        y = true_beta * x + np.random.randn(100) * 0.001
        
        kf = KalmanFilterModel(transition_cov=0.001, observation_cov=0.01)
        kf.build(n_dim_state=2, n_dim_obs=1)
        beta_est = kf.get_dynamic_hedge_ratio(y, x)
        print(f"  True beta (last 5): {true_beta[-5:]}")
        print(f"  Estimated beta (last 5): {beta_est[-5:]}")
    
    print("\nTesting Ensemble...")
    ensemble = VolatilityForecaster()
    ensemble.add_model("GARCH", GARCHModel(GARCHConfig(model_type="GARCH")))
    ensemble.add_model("EGARCH", GARCHModel(GARCHConfig(model_type="EGARCH")))
    ensemble.add_model("RiskMetrics", RiskMetrics())
    ensemble.fit_all(returns)
    ens_fc = ensemble.ensemble_forecast(5, "equal")
    print(f"  Ensemble forecast: {ens_fc}")