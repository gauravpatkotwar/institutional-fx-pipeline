"""
Portfolio Optimization & Risk Management
=========================================
Institutional-grade portfolio construction:
- Hierarchical Risk Parity (HRP)
- CVaR / Mean-CVaR Optimization
- Black-Litterman Model
- Risk Budgeting / Equal Risk Contribution
- Factor Models (PCA, Fundamental)
- Stress Testing & Scenario Analysis
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from abc import ABC, abstractmethod
import warnings
warnings.filterwarnings("ignore")

try:
    import riskfolio as rp
    HAS_RISKFOLIO = True
except ImportError:
    HAS_RISKFOLIO = False
    print("riskfolio-lib not available")

try:
    import cvxpy as cp
    HAS_CVXPY = True
except ImportError:
    HAS_CVXPY = False

from scipy.optimize import minimize
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform
import quantstats as qs


@dataclass
class PortfolioConfig:
    """Portfolio optimization configuration."""
    # Optimization
    method: str = "hrp"  # hrp, cvar, mean_cvar, mv, risk_parity, black_litterman, min_var, max_div, max_sharpe
    risk_measure: str = "CVaR"  # MV, MAD, CVaR, EVaR, WR, CDaR, UCVaR
    
    # Constraints
    max_weight: float = 0.3
    min_weight: float = 0.0
    max_leverage: float = 1.0
    min_leverage: float = 0.0
    long_only: bool = True
    
    # Risk Budgeting
    risk_budget: Optional[np.ndarray] = None  # Target risk contributions
    
    # Black-Litterman
    views: Optional[Dict[str, float]] = None  # {asset: expected_return}
    view_confidences: Optional[Dict[str, float]] = None  # {asset: confidence 0-1}
    tau: float = 0.05  # Scaling factor
    
    # HRP
    linkage_method: str = "ward"
    distance_metric: str = "pearson"
    
    # CVaR
    cvar_alpha: float = 0.05
    
    # Transaction costs
    transaction_cost: float = 0.001  # 10 bps per trade
    
    # Rebalancing
    rebalance_threshold: float = 0.05  # 5% drift triggers rebalance


class PortfolioOptimizer(ABC):
    """Base portfolio optimizer."""
    
    @abstractmethod
    def optimize(self, returns: pd.DataFrame, **kwargs) -> np.ndarray:
        pass
    
    def get_weights(self) -> np.ndarray:
        return getattr(self, 'weights_', None)


class HRPOptimizer(PortfolioOptimizer):
    """
    Hierarchical Risk Parity (Lopez de Prado, 2016).
    
    Builds diversified portfolio using hierarchical clustering.
    No covariance inversion needed - works with singular matrices.
    """
    
    def __init__(self, config: PortfolioConfig = None):
        self.config = config or PortfolioConfig()
        self.weights_ = None
        self.clusters_ = None
    
    def optimize(self, returns: pd.DataFrame, **kwargs) -> np.ndarray:
        n_assets = len(returns.columns)
        
        # Correlation matrix
        corr = returns.corr(method=self.config.distance_metric)
        
        # Distance matrix
        dist = np.sqrt(0.5 * (1 - corr))
        np.fill_diagonal(dist.values, 0)
        
        # Hierarchical clustering
        link = linkage(squareform(dist), method=self.config.linkage_method)
        self.clusters_ = link
        
        # Quasi-diagonalization
        sorted_idx = self._quasi_diagonalize(link)
        sorted_assets = returns.columns[sorted_idx].tolist()
        
        # Recursive bisection
        weights = self._recursive_bisection(returns[sorted_assets])
        
        # Map back to original order
        self.weights_ = np.zeros(n_assets)
        for i, asset in enumerate(sorted_assets):
            idx = returns.columns.get_loc(asset)
            self.weights_[idx] = weights[i]
        
        return self.weights_
    
    def _quasi_diagonalize(self, link: np.ndarray) -> np.ndarray:
        """Sort assets to place similar ones together."""
        n = int(link[-1, 3])
        clusters = [[int(link[i, 0]), int(link[i, 1])] for i in range(n - 1)]
        
        def sort_cluster(cluster):
            if len(cluster) == 1:
                return cluster
            left = cluster[0] if cluster[0] < n else sort_cluster(clusters[cluster[0] - n])
            right = cluster[1] if cluster[1] < n else sort_cluster(clusters[cluster[1] - n])
            return left + right
        
        return np.array(sort_cluster(clusters[-1]))
    
    def _recursive_bisection(self, returns: pd.DataFrame) -> np.ndarray:
        """Recursive bisection for risk parity."""
        n = len(returns.columns)
        weights = np.ones(n)
        
        # Risk of each asset (variance)
        asset_risk = returns.var().values
        
        # Initial allocation: inverse volatility
        ivp = 1 / asset_risk
        ivp = ivp / ivp.sum()
        weights = ivp
        
        # Cluster assets
        clusters = [list(range(n))]
        
        while len(clusters) > 0:
            new_clusters = []
            for cluster in clusters:
                if len(cluster) == 1:
                    continue
                
                # Split cluster in half
                mid = len(cluster) // 2
                left = cluster[:mid]
                right = cluster[mid:]
                
                # Risk of each sub-cluster
                left_returns = returns.iloc[:, left]
                right_returns = returns.iloc[:, right]
                
                left_risk = self._cluster_risk(left_returns)
                right_risk = self._cluster_risk(right_returns)
                
                # Allocate inverse risk
                total_risk = left_risk + right_risk
                alpha = 1 - left_risk / total_risk
                
                weights[left] *= alpha
                weights[right] *= (1 - alpha)
                
                new_clusters.append(left)
                new_clusters.append(right)
            
            clusters = new_clusters
        
        return weights / weights.sum()
    
    def _cluster_risk(self, returns: pd.DataFrame) -> float:
        """Compute cluster risk (variance of equal-weighted portfolio)."""
        if len(returns.columns) == 1:
            return returns.iloc[:, 0].var()
        ew = np.ones(len(returns.columns)) / len(returns.columns)
        port_ret = (returns * ew).sum(axis=1)
        return port_ret.var()


class CVaROptimizer(PortfolioOptimizer):
    """
    Conditional Value-at-Risk (CVaR) Optimization.
    
    Minimizes CVaR (Expected Shortfall) subject to return target.
    """
    
    def __init__(self, config: PortfolioConfig = None):
        self.config = config or PortfolioConfig()
        self.weights_ = None
    
    def optimize(
        self,
        returns: pd.DataFrame,
        target_return: float = None,
        **kwargs
    ) -> np.ndarray:
        if not HAS_CVXPY:
            raise ImportError("cvxpy required for CVaR optimization")
        
        n = len(returns.columns)
        T = len(returns)
        alpha = self.config.cvar_alpha
        
        # Variables
        w = cp.Variable(n)
        z = cp.Variable(T)
        var = cp.Variable()
        
        # Portfolio returns
        port_returns = returns.values @ w
        
        # CVaR formulation (Rockafellar & Uryasev, 2000)
        # minimize VaR + (1/(1-alpha)*T) * sum(max(0, -port_ret - VaR))
        objective = cp.Minimize(var + (1 / (1 - alpha) / T) * cp.sum(z))
        
        constraints = [
            z >= -port_returns - var,
            z >= 0,
            cp.sum(w) == 1,
            w >= self.config.min_weight if self.config.long_only else -self.config.max_weight,
            w <= self.config.max_weight
        ]
        
        if target_return is not None:
            constraints.append(port_returns @ np.ones(T) / T >= target_return)
        
        prob = cp.Problem(objective, constraints)
        prob.solve(solver=cp.ECOS, verbose=False)
        
        if prob.status in ["optimal", "optimal_inaccurate"]:
            self.weights_ = w.value
            return self.weights_
        else:
            raise RuntimeError(f"Optimization failed: {prob.status}")


class RiskParityOptimizer(PortfolioOptimizer):
    """
    Risk Parity / Equal Risk Contribution (ERC).
    
    Each asset contributes equally to portfolio risk.
    """
    
    def __init__(self, config: PortfolioConfig = None):
        self.config = config or PortfolioConfig()
        self.weights_ = None
    
    def optimize(self, returns: pd.DataFrame, risk_budget: np.ndarray = None, **kwargs) -> np.ndarray:
        n = len(returns.columns)
        cov = returns.cov().values
        
        if risk_budget is None:
            risk_budget = np.ones(n) / n
        elif self.config.risk_budget is not None:
            risk_budget = self.config.risk_budget
        
        # Objective: minimize sum of squared deviations from target risk contributions
        def objective(w):
            w = w / w.sum()  # Normalize
            port_vol = np.sqrt(w @ cov @ w)
            marginal_risk = (cov @ w) / port_vol
            risk_contrib = w * marginal_risk
            return np.sum((risk_contrib - risk_budget * port_vol) ** 2)
        
        # Constraints
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
        ]
        
        bounds = [(self.config.min_weight, self.config.max_weight) for _ in range(n)]
        
        # Initial guess: inverse volatility
        iv = 1 / np.sqrt(np.diag(cov))
        x0 = iv / iv.sum()
        
        result = minimize(
            objective, x0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000}
        )
        
        if result.success:
            self.weights_ = result.x / result.x.sum()
            return self.weights_
        else:
            raise RuntimeError(f"Risk parity optimization failed: {result.message}")


class MeanVarianceOptimizer(PortfolioOptimizer):
    """
    Classic Mean-Variance Optimization (Markowitz).
    
    Maximize Sharpe ratio or minimize variance for target return.
    """
    
    def __init__(self, config: PortfolioConfig = None):
        self.config = config or PortfolioConfig()
        self.weights_ = None
    
    def optimize(
        self,
        returns: pd.DataFrame,
        target_return: float = None,
        risk_free: float = 0.0,
        **kwargs
    ) -> np.ndarray:
        n = len(returns.columns)
        mu = returns.mean().values * 252  # Annualized
        cov = returns.cov().values * 252  # Annualized
        
        def neg_sharpe(w):
            w = w / w.sum()
            port_ret = w @ mu
            port_vol = np.sqrt(w @ cov @ w)
            return -(port_ret - risk_free) / port_vol
        
        def portfolio_variance(w):
            w = w / w.sum()
            return w @ cov @ w
        
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        bounds = [(self.config.min_weight, self.config.max_weight) for _ in range(n)]
        
        if target_return is not None:
            # Minimize variance for target return
            constraints.append({
                'type': 'eq',
                'fun': lambda w: (w / w.sum()) @ mu - target_return
            })
            result = minimize(portfolio_variance, np.ones(n)/n, method='SLSQP', bounds=bounds, constraints=constraints)
        else:
            # Maximize Sharpe
            result = minimize(neg_sharpe, np.ones(n)/n, method='SLSQP', bounds=bounds, constraints=constraints)
        
        if result.success:
            self.weights_ = result.x / result.x.sum()
            return self.weights_
        else:
            raise RuntimeError(f"Mean-variance optimization failed: {result.message}")


class BlackLittermanOptimizer(PortfolioOptimizer):
    """
    Black-Litterman Model.
    
    Combines market equilibrium with investor views.
    """
    
    def __init__(self, config: PortfolioConfig = None):
        self.config = config or PortfolioConfig()
        self.weights_ = None
        self.posterior_mu_ = None
        self.posterior_cov_ = None
    
    def optimize(
        self,
        returns: pd.DataFrame,
        market_caps: np.ndarray = None,
        risk_aversion: float = 3.0,
        **kwargs
    ) -> np.ndarray:
        n = len(returns.columns)
        
        # Market equilibrium returns (implied)
        if market_caps is None:
            market_caps = np.ones(n)
        market_weights = market_caps / market_caps.sum()
        
        cov = returns.cov().values * 252
        pi = risk_aversion * cov @ market_weights  # Implied equilibrium returns
        
        # Views
        if self.config.views is None:
            # No views - return market weights
            self.weights_ = market_weights
            return self.weights_
        
        # Build view matrix P and view vector Q
        k = len(self.config.views)
        assets = list(self.config.views.keys())
        
        P = np.zeros((k, n))
        Q = np.zeros(k)
        Omega = np.zeros((k, k))
        
        for i, asset in enumerate(assets):
            idx = returns.columns.get_loc(asset)
            P[i, idx] = 1.0
            Q[i] = self.config.views[asset]
            conf = self.config.view_confidences.get(asset, 0.5) if self.config.view_confidences else 0.5
            # Omega diagonal: proportional to confidence
            Omega[i, i] = (1 - conf) / conf * (P[i] @ cov @ P[i].T) if conf > 0 else 1e6
        
        # Posterior (Black-Litterman formula)
        tau = self.config.tau
        M1 = np.linalg.inv(tau * cov)
        M2 = P.T @ np.linalg.inv(Omega) @ P
        M3 = np.linalg.inv(tau * cov) @ pi
        M4 = P.T @ np.linalg.inv(Omega) @ Q
        
        posterior_cov = np.linalg.inv(M1 + M2)
        posterior_mu = posterior_cov @ (M3 + M4)
        
        self.posterior_mu_ = posterior_mu
        self.posterior_cov_ = posterior_cov
        
        # Optimize with posterior
        def neg_sharpe(w):
            w = w / w.sum()
            port_ret = w @ posterior_mu
            port_vol = np.sqrt(w @ posterior_cov @ w)
            return -port_ret / port_vol
        
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        bounds = [(self.config.min_weight, self.config.max_weight) for _ in range(n)]
        
        result = minimize(neg_sharpe, np.ones(n)/n, method='SLSQP', bounds=bounds, constraints=constraints)
        
        if result.success:
            self.weights_ = result.x / result.x.sum()
            return self.weights_
        else:
            raise RuntimeError(f"Black-Litterman optimization failed: {result.message}")


class PortfolioRiskManager:
    """
    Portfolio risk management and monitoring.
    """
    
    def __init__(self, config: PortfolioConfig = None):
        self.config = config or PortfolioConfig()
    
    def compute_risk_metrics(self, returns: pd.DataFrame, weights: np.ndarray) -> Dict:
        """Compute comprehensive risk metrics."""
        port_returns = (returns @ weights).dropna()
        
        if len(port_returns) == 0:
            return {}
        
        # Basic metrics
        mean_ret = port_returns.mean() * 252
        vol = port_returns.std() * np.sqrt(252)
        sharpe = mean_ret / vol if vol > 0 else 0
        
        # Drawdown
        equity = (1 + port_returns).cumprod()
        peak = equity.expanding().max()
        dd = (equity - peak) / peak
        max_dd = dd.min()
        
        # VaR / CVaR
        alpha = self.config.cvar_alpha
        var = -port_returns.quantile(alpha)
        cvar = -port_returns[port_returns <= -var].mean()
        
        # Tail risk
        skew = port_returns.skew()
        kurt = port_returns.kurtosis()
        
        # Risk contributions
        cov = returns.cov().values * 252
        port_vol_annual = np.sqrt(weights @ cov @ weights)
        marginal_risk = (cov @ weights) / port_vol_annual
        risk_contrib = weights * marginal_risk / port_vol_annual
        
        # Concentration
        hhi = np.sum(weights ** 2)  # Herfindahl-Hirschman Index
        effective_n = 1 / hhi if hhi > 0 else 0
        
        return {
            "mean_return_annual": mean_ret,
            "volatility_annual": vol,
            "sharpe_ratio": sharpe,
            "max_drawdown": max_dd,
            "var_95": var,
            "cvar_95": cvar,
            "skewness": skew,
            "kurtosis": kurt,
            "risk_contributions": risk_contrib,
            "hhi": hhi,
            "effective_n_assets": effective_n,
            "max_weight": weights.max(),
            "min_weight": weights.min(),
            "n_assets": (weights > 0.001).sum()
        }
    
    def stress_test(
        self,
        returns: pd.DataFrame,
        weights: np.ndarray,
        scenarios: Dict[str, Dict[str, float]] = None
    ) -> Dict:
        """Stress test portfolio under various scenarios."""
        if scenarios is None:
            scenarios = {
                "2008_crisis": {"equity": -0.4, "fx_vol": 3.0},
                "covid_crash": {"equity": -0.35, "fx_vol": 2.5},
                "flash_crash": {"equity": -0.1, "fx_vol": 5.0},
                "rate_shock": {"rates": 0.02, "fx_vol": 1.5},
            }
        
        results = {}
        port_returns = (returns @ weights).dropna()
        
        for name, shock in scenarios.items():
            # Simple stress: scale returns by shock factor
            if "equity" in shock:
                stressed = port_returns * (1 + shock["equity"])
            elif "fx_vol" in shock:
                stressed = port_returns * shock["fx_vol"]
            else:
                stressed = port_returns
            
            equity_curve = (1 + stressed).cumprod()
            peak = equity_curve.expanding().max()
            dd = (equity_curve - peak) / peak
            
            results[name] = {
                "total_return": (equity_curve.iloc[-1] - 1) * 100,
                "max_drawdown": dd.min() * 100,
                "worst_day": stressed.min() * 100,
                "var_95": -stressed.quantile(0.05) * 100
            }
        
        return results
    
    def check_rebalance_needed(
        self,
        current_weights: np.ndarray,
        target_weights: np.ndarray,
        threshold: float = None
    ) -> Tuple[bool, np.ndarray]:
        """Check if rebalancing is needed."""
        if threshold is None:
            threshold = self.config.rebalance_threshold
        
        drift = np.abs(current_weights - target_weights).sum() / 2
        return drift > threshold, target_weights - current_weights


class PortfolioAnalyzer:
    """
    Performance analysis and attribution.
    """
    
    @staticmethod
    def performance_report(returns: pd.DataFrame, weights: np.ndarray, benchmark: pd.Series = None) -> Dict:
        """Generate comprehensive performance report."""
        port_returns = (returns @ weights).dropna()
        
        report = {}
        
        # Use quantstats if available
        if HAS_RISKFOLIO and qs:
            try:
                report["quantstats"] = qs.reports.metrics(port_returns, benchmark=benchmark, mode="full")
            except:
                pass
        
        # Manual metrics
        report["total_return"] = (1 + port_returns).prod() - 1
        report["annual_return"] = port_returns.mean() * 252
        report["annual_vol"] = port_returns.std() * np.sqrt(252)
        report["sharpe"] = report["annual_return"] / report["annual_vol"] if report["annual_vol"] > 0 else 0
        
        # Drawdown
        equity = (1 + port_returns).cumprod()
        peak = equity.expanding().max()
        dd = (equity - peak) / peak
        report["max_drawdown"] = dd.min()
        report["avg_drawdown"] = dd[dd < 0].mean()
        
        # VaR/CVaR
        report["var_95"] = -port_returns.quantile(0.05)
        report["cvar_95"] = -port_returns[port_returns <= -port_returns.quantile(0.05)].mean()
        
        # Rolling metrics
        window = 63  # ~3 months
        report["rolling_sharpe"] = (port_returns.rolling(window).mean() * 252 / 
                                     (port_returns.rolling(window).std() * np.sqrt(252)))
        report["rolling_vol"] = port_returns.rolling(window).std() * np.sqrt(252)
        
        return report
    
    @staticmethod
    def attribution_analysis(
        returns: pd.DataFrame,
        weights: np.ndarray,
        factor_returns: pd.DataFrame = None
    ) -> Dict:
        """Return attribution to factors/assets."""
        port_returns = (returns @ weights).dropna()
        
        if factor_returns is not None:
            # Factor model regression
            from sklearn.linear_model import LinearRegression
            X = factor_returns.loc[port_returns.index].values
            y = port_returns.values
            model = LinearRegression().fit(X, y)
            
            return {
                "factor_exposures": dict(zip(factor_returns.columns, model.coef_)),
                "factor_r2": model.score(X, y),
                "alpha": model.intercept_ * 252,
                "residual_vol": np.std(y - model.predict(X)) * np.sqrt(252)
            }
        else:
            # Asset attribution
            contrib = returns.mul(weights, axis=1)
            return {
                "asset_contributions": contrib.mean() * 252,
                "asset_contrib_pct": (contrib.mean() * 252 / port_returns.mean()) if port_returns.mean() != 0 else 0
            }


# Example usage
if __name__ == "__main__":
    # Generate sample returns for 5 currency pairs
    np.random.seed(42)
    n = 1000
    dates = pd.date_range("2022-01-01", periods=n, freq="D")
    
    symbols = ["EUR/USD", "GBP/USD", "USD/JPY", "AUD/USD", "USD/CAD"]
    returns = pd.DataFrame(
        np.random.randn(n, 5) * 0.005,
        index=dates,
        columns=symbols
    )
    # Add some correlation
    returns["GBP/USD"] += returns["EUR/USD"] * 0.3
    returns["AUD/USD"] += returns["EUR/USD"] * 0.2
    
    print("Testing HRP...")
    hrp = HRPOptimizer(PortfolioConfig(method="hrp"))
    w_hrp = hrp.optimize(returns)
    print(f"  HRP weights: {dict(zip(symbols, w_hrp))}")
    
    print("\nTesting Risk Parity...")
    rp_opt = RiskParityOptimizer(PortfolioConfig(method="risk_parity"))
    w_rp = rp_opt.optimize(returns)
    print(f"  RP weights: {dict(zip(symbols, w_rp))}")
    
    print("\nTesting Mean-Variance...")
    mv = MeanVarianceOptimizer(PortfolioConfig(method="mv", max_weight=0.4))
    w_mv = mv.optimize(returns)
    print(f"  MV weights: {dict(zip(symbols, w_mv))}")
    
    print("\nTesting Black-Litterman...")
    bl = BlackLittermanOptimizer(PortfolioConfig(
        method="black_litterman",
        views={"EUR/USD": 0.10, "GBP/USD": 0.05},  # 10% and 5% expected returns
        view_confidences={"EUR/USD": 0.7, "GBP/USD": 0.5}
    ))
    w_bl = bl.optimize(returns, market_caps=np.array([100, 80, 120, 50, 60]))
    print(f"  BL weights: {dict(zip(symbols, w_bl))}")
    
    print("\nRisk Metrics:")
    rm = PortfolioRiskManager()
    for name, w in [("HRP", w_hrp), ("Risk Parity", w_rp), ("MV", w_mv)]:
        metrics = rm.compute_risk_metrics(returns, w)
        print(f"  {name}: Sharpe={metrics['sharpe_ratio']:.2f}, MaxDD={metrics['max_drawdown']*100:.1f}%, "
              f"VaR95={metrics['var_95']*100:.2f}%, Effective N={metrics['effective_n_assets']:.1f}")
    
    print("\nStress Tests:")
    stress = rm.stress_test(returns, w_hrp)
    for name, res in stress.items():
        print(f"  {name}: Return={res['total_return']:.1f}%, MaxDD={res['max_drawdown']:.1f}%")