"""
Bayesian Optimization & Uncertainty Quantification
===================================================
Integrates Optuna, PyMC/NumPyro, MAPIE for hyperparameter optimization,
Bayesian inference, and conformal prediction intervals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any, Callable
from pathlib import Path
import json
import warnings
warnings.filterwarnings("ignore")

try:
    import optuna
    from optuna.samplers import TPESampler, CmaEsSampler
    from optuna.pruners import MedianPruner, HyperbandPruner
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False

try:
    import pymc as pm
    import arviz as az
    HAS_PYMC = True
except ImportError:
    HAS_PYMC = False

try:
    import numpyro
    import numpyro.distributions as dist
    from numpyro.infer import MCMC, NUTS, Predictive
    from numpyro.infer.autoguide import AutoNormal
    from numpyro.contrib.control_flow import scan
    HAS_NUMPYRO = True
except ImportError:
    HAS_NUMPYRO = False

try:
    from mapie.classification import MapieClassifier
    from mapie.regression import MapieRegressor
    from mapie.metrics import classification_coverage_score, regression_coverage_score
    HAS_MAPIE = True
except ImportError:
    HAS_MAPIE = False

import lightgbm as lgb
import xgboost as xgb
from sklearn.model_selection import BaseCrossValidator
from sklearn.metrics import accuracy_score, log_loss
from sklearn.calibration import CalibratedClassifierCV
import joblib


@dataclass
class OptunaConfig:
    """Optuna hyperparameter optimization configuration."""
    n_trials: int = 100
    timeout: int = 3600  # seconds
    n_jobs: int = 4
    sampler: str = "tpe"  # "tpe", "cmaes"
    pruner: str = "median"  # "median", "hyperband", "none"
    direction: str = "maximize"
    study_name: str = "fx_optimization"
    storage: str = None  # e.g., "sqlite:///optuna.db"
    load_if_exists: bool = True


@dataclass
class BayesianConfig:
    """Bayesian inference configuration."""
    use_pymc: bool = True
    use_numpyro: bool = False
    draws: int = 1000
    tune: int = 1000
    chains: int = 4
    target_accept: float = 0.9
    random_seed: int = 42


@dataclass
class ConformalConfig:
    """Conformal prediction configuration."""
    alpha: float = 0.1  # 90% coverage
    method: str = "split"  # "split", "cv", "jackknife"
    cv: int = 5


class OptunaOptimizer:
    """
    Optuna-based hyperparameter optimization for per-pair models.
    Supports distributed optimization with pruning.
    """
    
    def __init__(self, config: OptunaConfig = None):
        self.config = config or OptunaConfig()
        self.study = None
        self.best_params = None
        self.best_value = None
    
    def create_study(self) -> optuna.Study:
        """Create Optuna study with configured sampler and pruner."""
        if not HAS_OPTUNA:
            raise ImportError("optuna not installed")
        
        # Sampler
        if self.config.sampler == "tpe":
            sampler = TPESampler(seed=42, multivariate=True, group=True)
        elif self.config.sampler == "cmaes":
            sampler = CmaEsSampler(seed=42)
        else:
            sampler = TPESampler()
        
        # Pruner
        if self.config.pruner == "median":
            pruner = MedianPruner(n_startup_trials=10, n_warmup_steps=20)
        elif self.config.pruner == "hyperband":
            pruner = HyperbandPruner(min_resource=10, max_resource=100)
        else:
            pruner = optuna.pruners.NopPruner()
        
        self.study = optuna.create_study(
            study_name=self.config.study_name,
            storage=self.config.storage,
            direction=self.config.direction,
            sampler=sampler,
            pruner=pruner,
            load_if_exists=self.config.load_if_exists
        )
        
        return self.study
    
    def optimize_lgbm(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cv: BaseCrossValidator,
        task: str = "classification",
        n_classes: int = 3
    ) -> Dict:
        """Optimize LightGBM hyperparameters."""
        
        def objective(trial: optuna.Trial) -> float:
            # Parameter space
            params = {
                "objective": "multiclass" if task == "classification" else "regression",
                "metric": "multi_logloss" if task == "classification" else "rmse",
                "verbosity": -1,
                "boosting_type": "gbdt",
                "num_class": n_classes if task == "classification" else 1,
                
                # Tuned parameters
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 10, 256),
                "max_depth": trial.suggest_int("max_depth", 3, 15),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
                "min_split_gain": trial.suggest_float("min_split_gain", 1e-8, 1.0, log=True),
                "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
                "early_stopping_rounds": 50,
            }
            
            # Cross-validation
            scores = []
            for train_idx, val_idx in cv.split(X, y):
                X_train, X_val = X[train_idx], X[val_idx]
                y_train, y_val = y[train_idx], y[val_idx]
                
                model = lgb.LGBMClassifier(**params) if task == "classification" else lgb.LGBMRegressor(**params)
                model.fit(
                    X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
                )
                
                if task == "classification":
                    y_pred = model.predict_proba(X_val)
                    score = -log_loss(y_val, y_pred)
                else:
                    y_pred = model.predict(X_val)
                    score = -np.mean((y_val - y_pred) ** 2)
                
                scores.append(score)
            
            mean_score = np.mean(scores)
            trial.report(mean_score, step=0)
            
            if trial.should_prune():
                raise optuna.TrialPruned()
            
            return mean_score
        
        if self.study is None:
            self.create_study()
        
        self.study.optimize(
            objective,
            n_trials=self.config.n_trials,
            timeout=self.config.timeout,
            n_jobs=self.config.n_jobs
        )
        
        self.best_params = self.study.best_params
        self.best_value = self.study.best_value
        
        return self.best_params
    
    def optimize_xgboost(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cv: BaseCrossValidator,
        task: str = "classification",
        n_classes: int = 3
    ) -> Dict:
        """Optimize XGBoost hyperparameters."""
        
        def objective(trial: optuna.Trial) -> float:
            params = {
                "objective": "multi:softprob" if task == "classification" else "reg:squarederror",
                "eval_metric": "mlogloss" if task == "classification" else "rmse",
                "verbosity": 0,
                "num_class": n_classes if task == "classification" else 1,
                
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 12),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "gamma": trial.suggest_float("gamma", 1e-8, 1.0, log=True),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
                "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
                "early_stopping_rounds": 50,
            }
            
            scores = []
            for train_idx, val_idx in cv.split(X, y):
                X_train, X_val = X[train_idx], X[val_idx]
                y_train, y_val = y[train_idx], y[val_idx]
                
                model = xgb.XGBClassifier(**params) if task == "classification" else xgb.XGBRegressor(**params)
                model.fit(
                    X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    verbose=False
                )
                
                if task == "classification":
                    y_pred = model.predict_proba(X_val)
                    score = -log_loss(y_val, y_pred)
                else:
                    y_pred = model.predict(X_val)
                    score = -np.mean((y_val - y_pred) ** 2)
                
                scores.append(score)
            
            mean_score = np.mean(scores)
            trial.report(mean_score, step=0)
            
            if trial.should_prune():
                raise optuna.TrialPruned()
            
            return mean_score
        
        if self.study is None:
            self.create_study()
        
        self.study.optimize(
            objective,
            n_trials=self.config.n_trials,
            timeout=self.config.timeout,
            n_jobs=self.config.n_jobs
        )
        
        self.best_params = self.study.best_params
        self.best_value = self.study.best_value
        
        return self.best_params
    
    def get_best_params(self) -> Dict:
        return self.best_params
    
    def get_best_value(self) -> float:
        return self.best_value
    
    def get_study(self) -> optuna.Study:
        return self.study
    
    def save_study(self, path: str):
        """Save study to disk."""
        if self.study:
            import pickle
            with open(path, "wb") as f:
                pickle.dump(self.study, f)
    
    @classmethod
    def load_study(cls, path: str) -> optuna.Study:
        import pickle
        with open(path, "rb") as f:
            return pickle.load(f)


class BayesianInference:
    """
    Bayesian inference with PyMC or NumPyro for:
    - Probabilistic time series models
    - Dynamic parameter estimation
    - Full posterior uncertainty
    """
    
    def __init__(self, config: BayesianConfig = None):
        self.config = config or BayesianConfig()
        self.trace = None
        self.model = None
    
    def fit_garch_bayesian(
        self,
        returns: np.ndarray,
        p: int = 1,
        q: int = 1
    ) -> Dict:
        """Bayesian GARCH(1,1) with full posterior."""
        if not HAS_PYMC:
            raise ImportError("pymc not installed")
        
        n = len(returns)
        returns_scaled = returns * 100  # Scale for numerical stability
        
        with pm.Model() as model:
            # Priors
            omega = pm.HalfNormal("omega", sigma=0.1)
            alpha = pm.HalfNormal("alpha", sigma=0.3)
            beta = pm.HalfNormal("beta", sigma=0.5)
            
            # GARCH recursion
            sigma2 = pm.Deterministic("sigma2", pm.math.zeros(n))
            sigma2 = sigma2[0] = pm.Deterministic("sigma2_0", omega / (1 - alpha - beta))
            
            for t in range(1, n):
                sigma2_t = omega + alpha * returns_scaled[t-1]**2 + beta * sigma2[t-1]
                sigma2 = pm.math.set_subtensor(sigma2[t], sigma2_t)
            
            # Likelihood
            pm.Normal("likelihood", mu=0, sigma=pm.math.sqrt(sigma2), observed=returns_scaled)
            
            # Sample
            trace = pm.sample(
                draws=self.config.draws,
                tune=self.config.tune,
                chains=self.config.chains,
                target_accept=self.config.target_accept,
                random_seed=self.config.random_seed
            )
        
        self.trace = trace
        self.model = model
        
        # Posterior summaries
        summary = az.summary(trace, var_names=["omega", "alpha", "beta"])
        
        return {
            "trace": trace,
            "summary": summary,
            "model": model
        }
    
    def fit_stochastic_volatility(
        self,
        returns: np.ndarray
    ) -> Dict:
        """Bayesian Stochastic Volatility model."""
        if not HAS_PYMC:
            raise ImportError("pymc not installed")
        
        n = len(returns)
        returns_scaled = returns * 100
        
        with pm.Model() as model:
            # Latent volatility
            sigma = pm.Exponential("sigma", 10)
            nu = pm.Exponential("nu", 1/10)
            
            # Latent log-volatility
            h = pm.GaussianRandomWalk("h", sigma=sigma, shape=n)
            
            # Likelihood with Student-t
            pm.StudentT("likelihood", nu=nu, mu=0, sigma=pm.math.exp(h/2), observed=returns_scaled)
            
            trace = pm.sample(
                draws=self.config.draws,
                tune=self.config.tune,
                chains=self.config.chains,
                target_accept=self.config.target_accept,
                random_seed=self.config.random_seed
            )
        
        self.trace = trace
        self.model = model
        
        return {
            "trace": trace,
            "summary": az.summary(trace, var_names=["sigma", "nu"]),
            "volatility": np.exp(trace.posterior["h"].mean(dim=["chain", "draw"]).values / 2)
        }
    
    def fit_dynamic_beta(
        self,
        returns_y: np.ndarray,
        returns_x: np.ndarray
    ) -> Dict:
        """Bayesian dynamic hedge ratio (beta) estimation."""
        if not HAS_PYMC:
            raise ImportError("pymc not installed")
        
        n = len(returns_y)
        
        with pm.Model() as model:
            # Dynamic beta as random walk
            beta_sigma = pm.HalfNormal("beta_sigma", sigma=0.1)
            beta_0 = pm.Normal("beta_0", mu=0, sigma=1)
            beta = pm.GaussianRandomWalk("beta", sigma=beta_sigma, shape=n, init_dist=pm.Normal.dist(mu=beta_0, sigma=1))
            
            # Intercept
            alpha = pm.Normal("alpha", mu=0, sigma=0.1)
            
            # Residual volatility
            sigma = pm.HalfNormal("sigma", sigma=0.1)
            
            # Expected returns
            mu = alpha + beta * returns_x
            
            # Likelihood
            pm.Normal("likelihood", mu=mu, sigma=sigma, observed=returns_y)
            
            trace = pm.sample(
                draws=self.config.draws,
                tune=self.config.tune,
                chains=self.config.chains,
                target_accept=self.config.target_accept,
                random_seed=self.config.random_seed
            )
        
        self.trace = trace
        
        return {
            "trace": trace,
            "beta_posterior": trace.posterior["beta"].mean(dim=["chain", "draw"]).values,
            "summary": az.summary(trace, var_names=["beta_sigma", "alpha", "sigma"])
        }
    
    def get_posterior_predictive(
        self,
        model: pm.Model,
        trace: az.InferenceData,
        n_samples: int = 1000
    ) -> az.InferenceData:
        """Generate posterior predictive samples."""
        with model:
            ppc = pm.sample_posterior_predictive(trace, var_names=["likelihood"], samples=n_samples)
        return ppc


class ConformalPredictor:
    """
    MAPIE-based conformal prediction for uncertainty quantification.
    Provides prediction intervals/sets with guaranteed coverage.
    """
    
    def __init__(self, config: ConformalConfig = None):
        self.config = config or ConformalConfig()
        self.mapie_model = None
        self.base_model = None
    
    def fit_classifier(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        cv: BaseCrossValidator = None
    ) -> "ConformalPredictor":
        """Fit MAPIE classifier for conformal prediction sets."""
        if not HAS_MAPIE:
            raise ImportError("mapie not installed")
        
        self.base_model = model
        self.mapie_model = MapieClassifier(
            estimator=model,
            method=self.config.method,
            cv=cv,
            n_jobs=-1
        )
        
        self.mapie_model.fit(X, y)
        return self
    
    def fit_regressor(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        cv: BaseCrossValidator = None
    ) -> "ConformalPredictor":
        """Fit MAPIE regressor for prediction intervals."""
        if not HAS_MAPIE:
            raise ImportError("mapie not installed")
        
        self.base_model = model
        self.mapie_model = MapieRegressor(
            estimator=model,
            method=self.config.method,
            cv=cv,
            n_jobs=-1
        )
        
        self.mapie_model.fit(X, y)
        return self
    
    def predict_with_intervals(
        self,
        X: np.ndarray,
        alpha: float = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict with prediction intervals (regression) or sets (classification)."""
        if self.mapie_model is None:
            raise ValueError("Model not fitted")
        
        if alpha is None:
            alpha = self.config.alpha
        
        if hasattr(self.mapie_model, "predict"):
            # Regression
            y_pred, y_pis = self.mapie_model.predict(X, alpha=alpha)
            return y_pred, y_pis
        else:
            # Classification
            y_pred, y_ps = self.mapie_model.predict(X, alpha=alpha)
            return y_pred, y_ps
    
    def evaluate_coverage(
        self,
        X: np.ndarray,
        y_true: np.ndarray,
        alpha: float = None
    ) -> Dict:
        """Evaluate coverage of prediction intervals."""
        if self.mapie_model is None:
            raise ValueError("Model not fitted")
        
        if alpha is None:
            alpha = self.config.alpha
        
        if hasattr(self.mapie_model, "predict"):
            # Regression
            y_pred, y_pis = self.mapie_model.predict(X, alpha=alpha)
            coverage = regression_coverage_score(y_true, y_pis[:, 0], y_pis[:, 1])
            width = np.mean(y_pis[:, 1] - y_pis[:, 0])
        else:
            # Classification
            y_pred, y_ps = self.mapie_model.predict(X, alpha=alpha)
            coverage = classification_coverage_score(y_true, y_ps)
            width = np.mean([len(ps) for ps in y_ps])
        
        return {
            "coverage": coverage,
            "target_coverage": 1 - alpha,
            "avg_width": width,
            "alpha": alpha
        }
    
    def get_prediction_intervals(self, X: np.ndarray) -> np.ndarray:
        """Get raw prediction intervals."""
        if self.mapie_model is None:
            raise ValueError("Model not fitted")
        
        y_pred, y_pis = self.mapie_model.predict(X, alpha=self.config.alpha)
        return y_pis


class BayesianModelPipeline:
    """
    Complete Bayesian pipeline:
    1. Optuna hyperparameter optimization
    2. Bayesian model fitting
    3. Conformal prediction intervals
    4. Model evaluation
    """
    
    def __init__(
        self,
        optuna_config: OptunaConfig = None,
        bayesian_config: BayesianConfig = None,
        conformal_config: ConformalConfig = None
    ):
        self.optuna_config = optuna_config or OptunaConfig()
        self.bayesian_config = bayesian_config or BayesianConfig()
        self.conformal_config = conformal_config or ConformalConfig()
        
        self.optuna_optimizer = OptunaOptimizer(self.optuna_config)
        self.bayesian_inference = BayesianInference(self.bayesian_config)
        self.conformal_predictor = ConformalPredictor(self.conformal_config)
        
        self.best_model = None
        self.best_params = None
    
    def optimize_and_fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cv: BaseCrossValidator,
        model_type: str = "lgbm",
        task: str = "classification",
        n_classes: int = 3,
        use_bayesian: bool = False,
        use_conformal: bool = True
    ) -> Dict:
        """
        Complete pipeline: optimize -> fit -> calibrate -> conformal.
        """
        results = {}
        
        # 1. Optuna hyperparameter optimization
        print(f"Optimizing {model_type} with Optuna...")
        if model_type == "lgbm":
            best_params = self.optuna_optimizer.optimize_lgbm(
                X, y, cv, task=task, n_classes=n_classes
            )
        elif model_type == "xgboost":
            best_params = self.optuna_optimizer.optimize_xgboost(
                X, y, cv, task=task, n_classes=n_classes
            )
        else:
            raise ValueError(f"Unknown model_type: {model_type}")
        
        self.best_params = best_params
        results["best_params"] = best_params
        results["best_cv_score"] = self.optuna_optimizer.get_best_value()
        
        # 2. Fit best model on full data
        print("Fitting best model on full data...")
        if model_type == "lgbm":
            model = lgb.LGBMClassifier(**best_params) if task == "classification" else lgb.LGBMRegressor(**best_params)
        elif model_type == "xgboost":
            model = xgb.XGBClassifier(**best_params) if task == "classification" else xgb.XGBRegressor(**best_params)
        
        model.fit(X, y)
        self.best_model = model
        
        # 3. Bayesian inference (optional)
        if use_bayesian and task == "regression":
            print("Running Bayesian inference...")
            # Use Bayesian inference for uncertainty
            # This would fit a Bayesian version of the model
            bayesian_results = self.bayesian_inference.fit_stochastic_volatility(
                # Use residuals for volatility modeling
                np.array([0])  # placeholder
            )
            results["bayesian"] = bayesian_results
        
        # 4. Conformal prediction
        if use_conformal:
            print("Fitting conformal predictor...")
            if task == "classification":
                self.conformal_predictor.fit_classifier(
                    CalibratedClassifierCV(model, cv=3),
                    X, y
                )
            else:
                self.conformal_predictor.fit_regressor(model, X, y)
            
            results["conformal"] = {
                "alpha": self.conformal_config.alpha,
                "method": self.conformal_config.method
            }
        
        # 5. Evaluate
        print("Evaluating...")
        if use_conformal:
            coverage_results = self.conformal_predictor.evaluate_coverage(X, y)
            results["coverage"] = coverage_results
        
        return results
    
    def predict_with_uncertainty(
        self,
        X: np.ndarray
    ) -> Dict:
        """Predict with uncertainty quantification."""
        if self.best_model is None:
            raise ValueError("Model not trained")
        
        results = {
            "predictions": self.best_model.predict(X)
        }
        
        if hasattr(self.best_model, "predict_proba"):
            results["probabilities"] = self.best_model.predict_proba(X)
        
        if self.conformal_predictor.mapie_model is not None:
            y_pred, y_uncertainty = self.conformal_predictor.predict_with_uncertainty(X)
            results["conformal_predictions"] = y_pred
            results["conformal_uncertainty"] = y_uncertainty
        
        return results


# =============================================================================
# Example Usage
# =============================================================================

if __name__ == "__main__":
    from institutional.models.ml_pipeline import PurgedKFoldCV
    
    # Generate sample data
    np.random.seed(42)
    n = 2000
    X = np.random.randn(n, 20)
    signal = X[:, 0] * 0.5 + X[:, 1] * -0.3
    y = np.digitize(signal + np.random.randn(n) * 0.5, bins=[-0.5, 0, 0.5]) + 1  # 0,1,2
    
    # Optuna config
    optuna_config = OptunaConfig(
        n_trials=20,
        timeout=300,
        n_jobs=2,
        sampler="tpe",
        pruner="median"
    )
    
    # Purged CV
    cv = PurgedKFoldCV(n_splits=3, pct_embargo=0.02)
    
    # Run optimization
    optimizer = OptunaOptimizer(optuna_config)
    best_params = optimizer.optimize_lgbm(X, y, cv, task="classification", n_classes=3)
    
    print(f"Best params: {best_params}")
    print(f"Best CV score: {optimizer.get_best_value():.4f}")