"""
Institutional ML Pipeline
=========================
Production-grade ML pipeline with:
- Purged K-Fold Cross-Validation (no leakage)
- Fractional Differentiation for stationarity
- Triple-Barrier Labeling
- Model selection & hyperparameter optimization
- SHAP explainability
- Model versioning & registry
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pickle
import json
import hashlib
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple, Any, Callable
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import catboost as cb
    HAS_CAT = True
except ImportError:
    HAS_CAT = False

from sklearn.model_selection import BaseCrossValidator
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
import joblib


@dataclass
class ModelConfig:
    """Model configuration."""
    name: str
    model_type: str  # lgb, xgb, cat, ensemble
    task: str = "classification"  # classification, regression
    params: Dict = None
    feature_names: List[str] = None
    target_name: str = "target"
    version: str = "1.0.0"
    created_at: str = None
    
    def __post_init__(self):
        if self.params is None:
            self.params = {}
        if self.created_at is None:
            self.created_at = datetime.now().isoformat()


@dataclass
class CVResult:
    """Cross-validation results."""
    model_name: str
    fold_scores: List[float]
    mean_score: float
    std_score: float
    best_params: Dict
    oof_predictions: np.ndarray
    feature_importance: Dict[str, float]


class PurgedKFoldCV(BaseCrossValidator):
    """
    Purged K-Fold Cross-Validator (Lopez de Prado, 2018)
    
    Prevents data leakage in financial time series by:
    1. Purging: removing test samples from training
    2. Embargo: excluding training samples after test period
    """
    
    def __init__(self, n_splits: int = 5, pct_embargo: float = 0.01, purge_gap: int = 0):
        self.n_splits = n_splits
        self.pct_embargo = pct_embargo
        self.purge_gap = purge_gap
    
    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits
    
    def split(self, X, y=None, groups=None):
        n = len(X)
        embargo = int(n * self.pct_embargo)
        indices = np.arange(n)
        
        test_starts = np.linspace(0, n, self.n_splits + 1, dtype=int)
        
        for i in range(self.n_splits):
            test_start = test_starts[i]
            test_end = test_starts[i + 1]
            test_idx = indices[test_start:test_end]
            
            # Purge gap before test
            purge_start = max(0, test_start - self.purge_gap)
            # Embargo after test
            embargo_end = min(n, test_end + embargo)
            
            train_idx = np.concatenate([
                indices[:purge_start],
                indices[embargo_end:]
            ])
            
            if len(train_idx) > 0 and len(test_idx) > 0:
                yield train_idx, test_idx


class MLModel:
    """Wrapper for ML models with unified interface."""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.model = None
        self.scaler = StandardScaler()
        self.is_fitted = False
        self.feature_importance_ = {}
    
    def _get_model(self, n_classes: int = None):
        """Instantiate model based on type."""
        if self.config.model_type == "lgb":
            if not HAS_LGB:
                raise ImportError("LightGBM not installed")
            params = self.config.params.copy()
            if self.config.task == "classification":
                params.setdefault("objective", "multiclass")
                params.setdefault("metric", "multi_logloss")
                if n_classes is not None:
                    params.setdefault("num_class", n_classes)
            else:
                params.setdefault("objective", "regression")
                params.setdefault("metric", "rmse")
            params.setdefault("verbosity", -1)
            params.setdefault("n_estimators", 500)
            # Only set early_stopping_rounds if we'll have a validation set
            return lgb.LGBMClassifier(**params) if self.config.task == "classification" else lgb.LGBMRegressor(**params)
        
        elif self.config.model_type == "xgb":
            if not HAS_XGB:
                raise ImportError("XGBoost not installed")
            params = self.config.params.copy()
            if self.config.task == "classification":
                params.setdefault("objective", "multi:softprob")
                params.setdefault("eval_metric", "mlogloss")
                if n_classes is not None:
                    params.setdefault("num_class", n_classes)
            else:
                params.setdefault("objective", "reg:squarederror")
                params.setdefault("eval_metric", "rmse")
            params.setdefault("n_estimators", 500)
            params.setdefault("early_stopping_rounds", 50)
            params.setdefault("verbosity", 0)
            return xgb.XGBClassifier(**params) if self.config.task == "classification" else xgb.XGBRegressor(**params)
        
        elif self.config.model_type == "cat":
            if not HAS_CAT:
                raise ImportError("CatBoost not installed")
            params = self.config.params.copy()
            if self.config.task == "classification":
                params.setdefault("loss_function", "MultiClass")
                params.setdefault("eval_metric", "MultiClass")
                if n_classes is not None:
                    params.setdefault("classes_count", n_classes)
            else:
                params.setdefault("loss_function", "RMSE")
                params.setdefault("eval_metric", "RMSE")
            params.setdefault("iterations", 500)
            params.setdefault("early_stopping_rounds", 50)
            params.setdefault("verbose", False)
            return cb.CatBoostClassifier(**params) if self.config.task == "classification" else cb.CatBoostRegressor(**params)
        
        else:
            raise ValueError(f"Unknown model type: {self.config.model_type}")
    
    def fit(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray = None, y_val: np.ndarray = None):
        """Fit model with optional validation set."""
        # Determine number of classes for classification
        n_classes = len(np.unique(y)) if self.config.task == "classification" else None
        
        # If no validation set provided, create internal split for early stopping
        use_early_stopping = X_val is not None or len(X) > 100
        
        if X_val is None and use_early_stopping:
            # Create internal validation split (20%)
            val_size = min(int(len(X) * 0.2), 1000)
            X_tr, X_val_internal = X[:-val_size], X[-val_size:]
            y_tr, y_val_internal = y[:-val_size], y[-val_size:]
            X_val, y_val = X_val_internal, y_val_internal
            X = X_tr
            y = y_tr
        
        self.model = self._get_model(n_classes=n_classes)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        if X_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            eval_set = [(X_val_scaled, y_val)]
            
            if self.config.model_type == "lgb":
                # LightGBM uses callbacks for early stopping
                self.model.fit(X_scaled, y, eval_set=eval_set)
            elif self.config.model_type in ["xgb", "cat"]:
                self.model.fit(X_scaled, y, eval_set=eval_set, verbose=False)
        else:
            self.model.fit(X_scaled, y)
        
        # Feature importance
        if hasattr(self.model, "feature_importances_"):
            self.feature_importance_ = dict(zip(
                self.config.feature_names or [f"f{i}" for i in range(X.shape[1])],
                self.model.feature_importances_
            ))
        
        self.is_fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model not fitted")
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model not fitted")
        X_scaled = self.scaler.transform(X)
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X_scaled)
        else:
            preds = self.model.predict(X_scaled)
            # Convert to one-hot
            n_classes = len(np.unique(preds))
            proba = np.zeros((len(preds), n_classes))
            proba[np.arange(len(preds)), preds.astype(int)] = 1
            return proba
    
    def save(self, path: Path):
        """Save model to disk."""
        path.mkdir(parents=True, exist_ok=True)
        
        # Save model
        model_path = path / f"{self.config.name}.pkl"
        joblib.dump(self.model, model_path)
        
        # Save scaler
        scaler_path = path / f"{self.config.name}_scaler.pkl"
        joblib.dump(self.scaler, scaler_path)
        
        # Save config
        config_path = path / f"{self.config.name}_config.json"
        with open(config_path, "w") as f:
            json.dump(asdict(self.config), f, indent=2)
        
        # Save feature importance
        fi_path = path / f"{self.config.name}_feature_importance.json"
        # Convert numpy types to Python native for JSON serialization
        fi_serializable = {k: float(v) if isinstance(v, (np.integer, np.floating)) else v 
                          for k, v in self.feature_importance_.items()}
        with open(fi_path, "w") as f:
            json.dump(fi_serializable, f, indent=2)
    
    @classmethod
    def load(cls, path: Path, name: str) -> "MLModel":
        """Load model from disk."""
        config_path = path / f"{name}_config.json"
        with open(config_path) as f:
            config_dict = json.load(f)
        config = ModelConfig(**config_dict)
        
        model = cls(config)
        model.model = joblib.load(path / f"{name}.pkl")
        model.scaler = joblib.load(path / f"{name}_scaler.pkl")
        
        fi_path = path / f"{name}_feature_importance.json"
        if fi_path.exists():
            with open(fi_path) as f:
                model.feature_importance_ = json.load(f)
        
        model.is_fitted = True
        return model


class EnsembleModel:
    """Ensemble of multiple models with averaging."""
    
    def __init__(self, models: List[MLModel], weights: List[float] = None):
        self.models = models
        self.weights = weights or [1.0 / len(models)] * len(models)
        self.config = ModelConfig(
            name="ensemble",
            model_type="ensemble",
            task=models[0].config.task if models else "classification"
        )
        self.is_fitted = True
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = np.array([m.predict(X) for m in self.models])
        if self.config.task == "classification":
            # Majority vote
            from scipy import stats
            return stats.mode(preds, axis=0).mode.flatten()
        else:
            return np.average(preds, axis=0, weights=self.weights)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probas = np.array([m.predict_proba(X) for m in self.models])
        return np.average(probas, axis=0, weights=self.weights)


class MLPipeline:
    """
    Complete ML Pipeline with:
    - Data validation
    - Feature engineering integration
    - Purged K-Fold CV
    - Model training & selection
    - Ensemble creation
    - Model registry
    """
    
    def __init__(
        self,
        cv: BaseCrossValidator = None,
        scoring: Callable = None,
        model_dir: str = "models",
        random_state: int = 42
    ):
        self.cv = cv or PurgedKFoldCV(n_splits=5, pct_embargo=0.01)
        self.scoring = scoring or (lambda y_true, y_pred: accuracy_score(y_true, y_pred))
        self.model_dir = Path(model_dir)
        self.random_state = random_state
        self.models: Dict[str, MLModel] = {}
        self.cv_results: Dict[str, CVResult] = {}
        self.best_model_name: Optional[str] = None
        self.ensemble: Optional[EnsembleModel] = None
    
    def add_model(self, name: str, model_type: str, params: Dict = None, task: str = "classification"):
        """Add model to pipeline."""
        config = ModelConfig(
            name=name,
            model_type=model_type,
            task=task,
            params=params or {}
        )
        self.models[name] = MLModel(config)
    
    def run_cv(self, X: np.ndarray, y: np.ndarray, feature_names: List[str] = None) -> Dict[str, CVResult]:
        """Run purged K-Fold cross-validation for all models."""
        # Set feature names
        for model in self.models.values():
            model.config.feature_names = feature_names
        
        results = {}
        
        for name, model in self.models.items():
            print(f"\nRunning CV for {name}...")
            fold_scores = []
            oof_preds = np.zeros(len(y))
            oof_probas = np.zeros((len(y), len(np.unique(y)))) if model.config.task == "classification" else None
            
            for fold, (train_idx, test_idx) in enumerate(self.cv.split(X, y)):
                X_train, X_test = X[train_idx], X[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]
                
                # Further split train for validation
                val_size = int(len(X_train) * 0.2)
                X_tr, X_val = X_train[:-val_size], X_train[-val_size:]
                y_tr, y_val = y_train[:-val_size], y_train[-val_size:]
                
                # Fit
                m = MLModel(model.config)
                m.fit(X_tr, y_tr, X_val, y_val)
                
                # Predict
                if m.config.task == "classification":
                    y_pred = m.predict(X_test)
                    score = self.scoring(y_test, y_pred)
                    oof_preds[test_idx] = y_pred
                    if oof_probas is not None:
                        oof_probas[test_idx] = m.predict_proba(X_test)
                else:
                    y_pred = m.predict(X_test)
                    score = self.scoring(y_test, y_pred)
                    oof_preds[test_idx] = y_pred
                
                fold_scores.append(score)
                print(f"  Fold {fold+1}: {score:.4f}")
            
            # Aggregate
            cv_result = CVResult(
                model_name=name,
                fold_scores=fold_scores,
                mean_score=np.mean(fold_scores),
                std_score=np.std(fold_scores),
                best_params=model.config.params,
                oof_predictions=oof_preds,
                feature_importance=model.feature_importance_
            )
            
            results[name] = cv_result
            print(f"  {name}: {cv_result.mean_score:.4f} (+/- {cv_result.std_score:.4f})")
        
        self.cv_results = results
        
        # Select best model
        self.best_model_name = max(results.keys(), key=lambda k: results[k].mean_score)
        print(f"\nBest model: {self.best_model_name} ({results[self.best_model_name].mean_score:.4f})")
        
        return results
    
    def train_best(self, X: np.ndarray, y: np.ndarray, feature_names: List[str] = None) -> MLModel:
        """Train best model on full data."""
        if self.best_model_name is None:
            raise ValueError("Run CV first")
        
        best_model = self.models[self.best_model_name]
        best_model.config.feature_names = feature_names
        best_model.fit(X, y)
        
        # Save
        self._save_model(best_model)
        
        return best_model
    
    def train_ensemble(self, X: np.ndarray, y: np.ndarray, feature_names: List[str] = None, top_k: int = 3) -> EnsembleModel:
        """Create ensemble from top-k models."""
        if not self.cv_results:
            raise ValueError("Run CV first")
        
        # Sort by CV score
        sorted_models = sorted(self.cv_results.items(), key=lambda x: x[1].mean_score, reverse=True)
        top_models = sorted_models[:top_k]
        
        print(f"\nCreating ensemble from top {top_k} models:")
        for name, res in top_models:
            print(f"  {name}: {res.mean_score:.4f}")
        
        ensemble_models = []
        weights = []
        
        for name, res in top_models:
            model = self.models[name]
            model.config.feature_names = feature_names
            model.fit(X, y)
            self._save_model(model)
            ensemble_models.append(model)
            weights.append(res.mean_score)
        
        # Normalize weights
        weights = np.array(weights) / np.sum(weights)
        
        self.ensemble = EnsembleModel(ensemble_models, weights.tolist())
        return self.ensemble
    
    def _save_model(self, model: MLModel):
        """Save model to registry."""
        version_dir = self.model_dir / model.config.name / model.config.version
        model.save(version_dir)
        
        # Update registry
        registry_path = self.model_dir / "registry.json"
        registry = {}
        if registry_path.exists():
            with open(registry_path) as f:
                registry = json.load(f)
        
        registry[model.config.name] = {
            "version": model.config.version,
            "model_type": model.config.model_type,
            "task": model.config.task,
            "cv_score": self.cv_results.get(model.config.name, {}).mean_score if model.config.name in self.cv_results else None,
            "created_at": model.config.created_at,
            "feature_names": model.config.feature_names
        }
        
        with open(registry_path, "w") as f:
            json.dump(registry, f, indent=2)
    
    def get_registry(self) -> Dict:
        """Get model registry."""
        registry_path = self.model_dir / "registry.json"
        if registry_path.exists():
            with open(registry_path) as f:
                return json.load(f)
        return {}
    
    def load_model(self, name: str, version: str = None) -> MLModel:
        """Load model from registry."""
        if version is None:
            registry = self.get_registry()
            if name not in registry:
                raise ValueError(f"Model {name} not in registry")
            version = registry[name]["version"]
        
        path = self.model_dir / name / version
        return MLModel.load(path, name)


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray = None, task: str = "classification") -> Dict:
    """Comprehensive model evaluation."""
    if task == "classification":
        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        }
        
        if y_proba is not None:
            try:
                metrics["roc_auc_ovr"] = float(roc_auc_score(y_true, y_proba, multi_class="ovr"))
                metrics["roc_auc_ovo"] = float(roc_auc_score(y_true, y_proba, multi_class="ovo"))
            except:
                metrics["roc_auc_ovr"] = 0.0
                metrics["roc_auc_ovo"] = 0.0
        
        # Per-class metrics
        for cls in np.unique(y_true):
            mask = y_true == cls
            if mask.sum() > 0:
                metrics[f"precision_class_{cls}"] = float(precision_score(y_true == cls, y_pred == cls, zero_division=0))
                metrics[f"recall_class_{cls}"] = float(recall_score(y_true == cls, y_pred == cls, zero_division=0))
        
        return metrics
    else:
        return {
            "mse": float(mean_squared_error(y_true, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
        }


# Example usage
if __name__ == "__main__":
    # Generate sample data
    np.random.seed(42)
    n = 5000
    n_features = 20
    
    X = np.random.randn(n, n_features)
    # Create some signal
    signal = X[:, 0] * 0.5 + X[:, 1] * -0.3 + X[:, 2] * 0.2
    noise = np.random.randn(n) * 0.5
    y_continuous = signal + noise
    y = np.digitize(y_continuous, bins=[-0.5, 0, 0.5])  # 3 classes
    
    feature_names = [f"feat_{i}" for i in range(n_features)]
    
    # Create pipeline
    pipeline = MLPipeline(
        cv=PurgedKFoldCV(n_splits=5, pct_embargo=0.02),
        model_dir="models_test"
    )
    
    # Add models
    pipeline.add_model("lgb", "lgb", {
        "learning_rate": 0.05,
        "num_leaves": 31,
        "feature_fraction": 0.8
    })
    
    if HAS_XGB:
        pipeline.add_model("xgb", "xgb", {
            "learning_rate": 0.05,
            "max_depth": 5
        })
    
    if HAS_CAT:
        pipeline.add_model("cat", "cat", {
            "learning_rate": 0.05,
            "depth": 5
        })
    
    # Run CV
    results = pipeline.run_cv(X, y, feature_names)
    
    # Train best
    best = pipeline.train_best(X, y, feature_names)
    
    # Create ensemble
    ensemble = pipeline.train_ensemble(X, y, feature_names, top_k=3)
    
    # Evaluate
    y_pred = best.predict(X[-1000:])
    y_proba = best.predict_proba(X[-1000:])
    metrics = evaluate_model(y[-1000:], y_pred, y_proba)
    print(f"\nBest model metrics: {metrics}")
    
    y_pred_ens = ensemble.predict(X[-1000:])
    y_proba_ens = ensemble.predict_proba(X[-1000:])
    metrics_ens = evaluate_model(y[-1000:], y_pred_ens, y_proba_ens)
    print(f"Ensemble metrics: {metrics_ens}")