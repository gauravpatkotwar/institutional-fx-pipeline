"""
Meta-Labeling & Regime Filtering
=================================
Implements:
- Meta-labeling (primary signal + secondary meta-model)
- Hidden Markov Models for regime detection (hmmlearn)
- CalibratedClassifierCV for probability calibration
- Dynamic position sizing based on meta-model confidence
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any, Callable
from abc import ABC, abstractmethod
import warnings
warnings.filterwarnings("ignore")

try:
    from hmmlearn import hmm
    HAS_HMM = True
except ImportError:
    HAS_HMM = False

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import BaseCrossValidator
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
import joblib


@dataclass
class MetaLabelConfig:
    """Configuration for meta-labeling."""
    # Primary signal
    primary_model_type: str = "lgbm"  # Type of primary model
    primary_params: Dict = None
    
    # Meta-model
    meta_model_type: str = "calibrated_lr"  # "calibrated_lr", "rf", "gb", "lgbm"
    meta_params: Dict = None
    calibration_method: str = "isotonic"  # "isotonic", "sigmoid"
    calibration_cv: int = 3
    
    # Thresholding
    prob_threshold: float = 0.55  # Minimum meta-probability to trade
    max_position_multiplier: float = 2.0  # Max position scaling
    min_position_multiplier: float = 0.0  # Min position scaling
    
    # Triple-barrier for meta-labels
    profit_target_pips: int = 20
    stop_loss_pips: int = 10
    max_holding_bars: int = 20
    
    def __post_init__(self):
        if self.primary_params is None:
            self.primary_params = {}
        if self.meta_params is None:
            self.meta_params = {}


@dataclass
class HMMConfig:
    """Configuration for HMM regime detection."""
    n_states: int = 3  # Number of regimes
    covariance_type: str = "full"  # "full", "diag", "tied", "spherical"
    n_iter: int = 100
    tol: float = 1e-4
    random_state: int = 42
    
    # Feature engineering for HMM
    feature_windows: List[int] = None
    use_returns: bool = True
    use_volatility: bool = True
    use_volume: bool = False
    
    def __post_init__(self):
        if self.feature_windows is None:
            self.feature_windows = [20, 50, 100]


class PrimarySignalGenerator(ABC):
    """Abstract base class for primary signal generators."""
    
    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "PrimarySignalGenerator":
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        pass
    
    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        pass


class MetaLabeler:
    """
    Meta-Labeling implementation (Lopez de Prado, 2018).
    
    Primary signal generates directional bets.
    Meta-model predicts probability of primary trade success.
    Position size = primary_direction * meta_probability * base_size
    """
    
    def __init__(self, config: MetaLabelConfig = None):
        self.config = config or MetaLabelConfig()
        self.primary_model = None
        self.meta_model = None
        self.scaler = StandardScaler()
        self.feature_names = []
        self.is_fitted = False
    
    def _create_primary_model(self, n_classes: int = 3):
        """Create primary signal model."""
        if self.config.primary_model_type == "lgbm":
            import lightgbm as lgb
            params = {"objective": "multiclass", "verbosity": -1, "n_estimators": 300, "num_class": n_classes}
            params.update(self.config.primary_params)
            return lgb.LGBMClassifier(**params)
        elif self.config.primary_model_type == "xgb":
            import xgboost as xgb
            params = {"objective": "multi:softprob", "verbosity": 0, "n_estimators": 300, "num_class": n_classes}
            params.update(self.config.primary_params)
            return xgb.XGBClassifier(**params)
        elif self.config.primary_model_type == "rf":
            params = {"n_estimators": 200, "max_depth": 10}
            params.update(self.config.primary_params)
            return RandomForestClassifier(**params)
        else:
            raise ValueError(f"Unknown primary model: {self.config.primary_model_type}")
    
    def _create_meta_model(self):
        """Create meta-model with calibration."""
        base_model = None
        
        if self.config.meta_model_type == "calibrated_lr":
            base = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")
        elif self.config.meta_model_type == "rf":
            base = RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced")
        elif self.config.meta_model_type == "gb":
            base = GradientBoostingClassifier(n_estimators=200, max_depth=4)
        elif self.config.meta_model_type == "lgbm":
            import lightgbm as lgb
            base = lgb.LGBMClassifier(n_estimators=200, verbosity=-1)
        else:
            base = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")
        
        # Apply custom params
        if self.config.meta_params:
            base.set_params(**self.config.meta_params)
        
        # Wrap with calibration
        calibrated = CalibratedClassifierCV(
            base,
            method=self.config.calibration_method,
            cv=self.config.calibration_cv
        )
        
        return calibrated
    
    def _generate_triple_barrier_labels(
        self, 
        prices: np.ndarray,
        profit_target: float,
        stop_loss: float,
        max_holding: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate triple-barrier labels using Numba."""
        from institutional.core.high_performance import triple_barrier_labels_numba
        return triple_barrier_labels_numba(prices, profit_target, stop_loss, max_holding)
    
    def fit(
        self,
        X: np.ndarray,
        prices: np.ndarray,
        feature_names: List[str] = None,
        val_split: float = 0.2
    ) -> "MetaLabeler":
        """
        Fit meta-labeling pipeline:
        1. Generate triple-barrier labels from prices
        2. Train primary model on features X
        3. Generate primary predictions on validation set
        4. Create meta-labels (1 if primary correct, 0 if wrong)
        5. Train meta-model on validation predictions
        """
        # Generate triple-barrier labels
        pip_size = 0.0001  # Default, will be overridden per-pair
        profit_target = self.config.profit_target_pips * pip_size
        stop_loss = self.config.stop_loss_pips * pip_size
        
        labels, barrier_hit, holding = self._generate_triple_barrier_labels(
            prices, profit_target, stop_loss, self.config.max_holding_bars
        )
        
        # Shift labels to predict next period
        labels_shifted = np.roll(labels, -1)
        labels_shifted = labels_shifted[:-1]
        X_aligned = X[:-1]
        
        # Map from [-1, 1] to [0, 1, 2]
        y = labels_shifted + 1
        
        # Train/validation split
        n = len(X_aligned)
        split_idx = int(n * (1 - val_split))
        X_train, X_val = X_aligned[:split_idx], X_aligned[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        # Handle NaN in scaled features
        X_train_scaled = pd.DataFrame(X_train_scaled).ffill().bfill().values
        X_val_scaled = pd.DataFrame(X_val_scaled).ffill().bfill().values
        
        # 1. Train primary model
        print("Training primary model...")
        n_classes = len(np.unique(y_train))
        self.primary_model = self._create_primary_model(n_classes=n_classes)
        self.primary_model.fit(X_train_scaled, y_train)
        
        # 2. Generate primary predictions on validation set
        val_pred = self.primary_model.predict(X_val_scaled)
        val_proba = self.primary_model.predict_proba(X_val_scaled)
        
        # Handle NaN in predictions
        val_pred = pd.Series(val_pred).ffill().bfill().values
        val_proba = pd.DataFrame(val_proba).ffill().bfill().values
        
        # 3. Create meta-labels: 1 if primary correct, 0 if wrong
        meta_labels = (val_pred == y_val).astype(int)
        
        # Meta-features: primary prediction + confidence + original features
        meta_features = np.hstack([
            X_val_scaled,
            val_proba,  # Class probabilities
            val_pred.reshape(-1, 1),  # Predicted class
            np.max(val_proba, axis=1).reshape(-1, 1),  # Max confidence
        ])
        
        # Handle NaN in meta_features
        meta_features = pd.DataFrame(meta_features).ffill().bfill().values
        
        # Final check for any remaining NaN
        if np.any(np.isnan(meta_features)):
            meta_features = np.nan_to_num(meta_features, nan=0.0)
        
        # 4. Train meta-model
        print("Training meta-model...")
        self.meta_model = self._create_meta_model()
        self.meta_model.fit(meta_features, meta_labels)
        
        # 5. Evaluate
        meta_pred = self.meta_model.predict(meta_features)
        meta_proba = self.meta_model.predict_proba(meta_features)[:, 1]
        
        meta_accuracy = accuracy_score(meta_labels, meta_pred)
        meta_brier = brier_score_loss(meta_labels, meta_proba)
        
        print(f"Primary accuracy: {accuracy_score(y_val, val_pred):.4f}")
        print(f"Meta accuracy: {meta_accuracy:.4f}")
        print(f"Meta Brier score: {meta_brier:.4f}")
        print(f"Meta prob > {self.config.prob_threshold}: {(meta_proba > self.config.prob_threshold).mean():.2%}")
        
        self.feature_names = feature_names or [f"f{i}" for i in range(X.shape[1])]
        self.is_fitted = True
        
        return self
    
    def predict(
        self, 
        X: np.ndarray,
        return_meta_proba: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict with meta-labeling.
        
        Returns:
            final_signal: -1, 0, 1 (position direction)
            meta_proba: Probability of primary trade success
        """
        if not self.is_fitted:
            raise ValueError("MetaLabeler not fitted")
        
        # Scale
        X_scaled = self.scaler.transform(X)
        
        # Handle NaN
        X_scaled = pd.DataFrame(X_scaled).ffill().bfill().values
        
        # Primary prediction
        primary_pred = self.primary_model.predict(X_scaled)
        primary_proba = self.primary_model.predict_proba(X_scaled)
        
        # Map from [0,1,2] to [-1,0,1]
        primary_signal = primary_pred - 1
        
        # Meta-features
        meta_features = np.hstack([
            X_scaled,
            primary_proba,
            primary_pred.reshape(-1, 1),
            np.max(primary_proba, axis=1).reshape(-1, 1),
        ])
        
        # Handle NaN
        meta_features = pd.DataFrame(meta_features).ffill().bfill().values
        if np.any(np.isnan(meta_features)):
            meta_features = np.nan_to_num(meta_features, nan=0.0)
        
        # Meta prediction
        meta_proba = self.meta_model.predict_proba(meta_features)[:, 1]
        
        # Apply threshold
        should_trade = meta_proba >= self.config.prob_threshold
        
        # Final signal: primary_signal * should_trade
        final_signal = primary_signal * should_trade
        
        if return_meta_proba:
            return final_signal, meta_proba
        return final_signal
    
    def predict_position_size(
        self,
        X: np.ndarray,
        base_size: float = 1.0
    ) -> np.ndarray:
        """
        Predict position size based on meta-probability.
        
        size = base_size * meta_proba * primary_direction
        """
        signal, meta_proba = self.predict(X, return_meta_proba=True)
        
        # Scale by meta-probability
        multiplier = np.clip(
            meta_proba / self.config.prob_threshold,
            self.config.min_position_multiplier,
            self.config.max_position_multiplier
        )
        
        sizes = base_size * signal * multiplier
        return sizes
    
    def evaluate(
        self,
        X: np.ndarray,
        prices: np.ndarray,
        feature_names: List[str] = None
    ) -> Dict:
        """Evaluate meta-labeling performance."""
        pip_size = 0.0001
        profit_target = self.config.profit_target_pips * pip_size
        stop_loss = self.config.stop_loss_pips * pip_size
        
        labels, _, _ = self._generate_triple_barrier_labels(
            prices, profit_target, stop_loss, self.config.max_holding_bars
        )
        labels_shifted = np.roll(labels, -1)[:-1]
        y = labels_shifted + 1
        X_aligned = X[:-1]
        
        # Predict
        signal, meta_proba = self.predict(X_aligned, return_meta_proba=True)
        
        # Evaluate
        results = {}
        results["signal_accuracy"] = accuracy_score(y, signal + 1)
        results["meta_proba_mean"] = meta_proba.mean()
        results["trade_fraction"] = (signal != 0).mean()
        results["meta_proba_threshold"] = self.config.prob_threshold
        
        # Per-class
        for cls in [0, 1, 2]:
            mask = y == cls
            if mask.sum() > 0:
                results[f"accuracy_class_{cls-1}"] = accuracy_score(y[mask], signal[mask] + 1)
        
        return results


class HMMRegimeDetector:
    """
    Hidden Markov Model for regime detection.
    
    Detects market regimes (trending up, trending down, ranging, high vol, etc.)
    Each state can have different optimal strategies.
    """
    
    def __init__(self, config: HMMConfig = None):
        self.config = config or HMMConfig()
        self.model = None
        self.scaler = StandardScaler()
        self.is_fitted = False
        self.state_mapping = {}  # Map state index to regime name
    
    def _prepare_features(self, df: pd.DataFrame) -> np.ndarray:
        """Prepare features for HMM."""
        features_list = []
        
        close = df["close"].values
        high = df.get("high", close)
        low = df.get("low", close)
        volume = df.get("volume", np.ones_like(close))
        
        if self.config.use_returns:
            for w in self.config.feature_windows:
                ret = np.log(close / np.roll(close, w))
                features_list.append(ret)
        
        if self.config.use_volatility:
            for w in self.config.feature_windows:
                ret = np.diff(np.log(close), prepend=np.log(close[0]))
                vol = pd.Series(ret).rolling(w).std().values
                features_list.append(vol)
        
        if self.config.use_volume and "volume" in df.columns:
            for w in self.config.feature_windows:
                vol_ratio = volume / pd.Series(volume).rolling(w).mean().values
                features_list.append(vol_ratio)
        
        if not features_list:
            raise ValueError("No features configured for HMM")
        
        # Stack and handle NaN
        X = np.column_stack(features_list)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        return X
    
    def fit(self, df: pd.DataFrame) -> "HMMRegimeDetector":
        """Fit HMM on price data."""
        X = self._prepare_features(df)
        
        # Scale
        X_scaled = self.scaler.fit_transform(X)
        
        # Fit HMM
        self.model = hmm.GaussianHMM(
            n_components=self.config.n_states,
            covariance_type=self.config.covariance_type,
            n_iter=self.config.n_iter,
            tol=self.config.tol,
            random_state=self.config.random_state
        )
        
        self.model.fit(X_scaled)
        self.is_fitted = True
        
        # Interpret states
        self._interpret_states(X_scaled)
        
        return self
    
    def _interpret_states(self, X_scaled: np.ndarray):
        """Interpret HMM states based on feature means."""
        # Get state sequence
        states = self.model.predict(X_scaled)
        
        # Compute mean features per state
        state_means = {}
        for i in range(self.config.n_states):
            mask = states == i
            if mask.sum() > 0:
                state_means[i] = X_scaled[mask].mean(axis=0)
        
        # Simple interpretation: sort by first feature (returns)
        sorted_states = sorted(state_means.keys(), key=lambda k: state_means[k][0])
        
        # Map to regime names
        regime_names = ["bear", "neutral", "bull"][:self.config.n_states]
        for idx, state_idx in enumerate(sorted_states):
            if idx < len(regime_names):
                self.state_mapping[state_idx] = regime_names[idx]
            else:
                self.state_mapping[state_idx] = f"state_{state_idx}"
    
    def predict(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Predict regime sequence and probabilities."""
        if not self.is_fitted:
            raise ValueError("HMM not fitted")
        
        X = self._prepare_features(df)
        X_scaled = self.scaler.transform(X)
        
        # Predict state sequence
        states = self.model.predict(X_scaled)
        
        # Get state probabilities
        log_prob, posteriors = self.model.decode(X_scaled, algorithm="viterbi")
        
        return states, posteriors
    
    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Get state probabilities."""
        if not self.is_fitted:
            raise ValueError("HMM not fitted")
        
        X = self._prepare_features(df)
        X_scaled = self.scaler.transform(X)
        
        _, posteriors = self.model.decode(X_scaled, algorithm="viterbi")
        return posteriors
    
    def get_state_characteristics(self, df: pd.DataFrame) -> Dict:
        """Get characteristics of each regime."""
        if not self.is_fitted:
            return {}
        
        states, posteriors = self.predict(df)
        
        characteristics = {}
        for i in range(self.config.n_states):
            mask = states == i
            regime_name = self.state_mapping.get(i, f"state_{i}")
            
            characteristics[regime_name] = {
                "state_index": i,
                "frequency": mask.mean(),
                "avg_duration": self._avg_duration(mask),
                "transition_matrix": self.model.transmat_.tolist(),
            }
        
        return characteristics
    
    def _avg_duration(self, mask: np.ndarray) -> float:
        """Calculate average duration of state."""
        if not mask.any():
            return 0
        # Find consecutive runs
        changes = np.diff(mask.astype(int))
        starts = np.where(changes == 1)[0] + 1
        ends = np.where(changes == -1)[0] + 1
        if mask[0]:
            starts = np.insert(starts, 0, 0)
        if mask[-1]:
            ends = np.append(ends, len(mask))
        durations = ends - starts
        return durations.mean() if len(durations) > 0 else 0
    
    def get_regime_signal(
        self, 
        df: pd.DataFrame,
        regime_mapping: Dict[str, int] = None
    ) -> np.ndarray:
        """
        Generate trading signal based on regime.
        
        Default mapping: bull=1, neutral=0, bear=-1
        """
        if regime_mapping is None:
            regime_mapping = {"bull": 1, "neutral": 0, "bear": -1}
        
        states, _ = self.predict(df)
        signals = np.zeros(len(states))
        
        for state_idx, regime_name in self.state_mapping.items():
            mask = states == state_idx
            signals[mask] = regime_mapping.get(regime_name, 0)
        
        return signals


class RegimeFilteredMetaLabeler:
    """
    Combines meta-labeling with regime filtering.
    
    Different meta-models per regime, or regime-dependent thresholds.
    """
    
    def __init__(
        self,
        meta_config: MetaLabelConfig = None,
        hmm_config: HMMConfig = None,
        regime_thresholds: Dict[str, float] = None
    ):
        self.meta_labeler = MetaLabeler(meta_config)
        self.hmm = HMMRegimeDetector(hmm_config)
        self.regime_thresholds = regime_thresholds or {
            "bull": 0.50,
            "neutral": 0.60,
            "bear": 0.65
        }
        self.is_fitted = False
    
    def fit(
        self,
        X: np.ndarray,
        prices: np.ndarray,
        df: pd.DataFrame,
        feature_names: List[str] = None
    ) -> "RegimeFilteredMetaLabeler":
        """Fit both HMM and meta-labeler."""
        print("Fitting HMM regime detector...")
        self.hmm.fit(df)
        
        print("Regime characteristics:")
        chars = self.hmm.get_state_characteristics(df)
        for regime, char in chars.items():
            print(f"  {regime}: freq={char['frequency']:.2%}, avg_dur={char['avg_duration']:.1f}")
        
        print("\nFitting meta-labeler...")
        self.meta_labeler.fit(X, prices, feature_names)
        
        self.is_fitted = True
        return self
    
    def predict(self, X: np.ndarray, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict with regime-dependent meta-threshold.
        
        Returns:
            signal: -1, 0, 1
            meta_proba: Probability of success
        """
        if not self.is_fitted:
            raise ValueError("Not fitted")
        
        # Get regime probabilities
        states, posteriors = self.hmm.predict(df)
        
        # Get meta-probabilities
        _, meta_proba = self.meta_labeler.predict(X, return_meta_proba=True)
        
        # Apply regime-specific threshold
        final_signal = np.zeros(len(X))
        
        for i in range(len(X)):
            # Get dominant regime
            state = states[i]
            regime_name = self.hmm.state_mapping.get(state, "neutral")
            threshold = self.regime_thresholds.get(regime_name, 0.55)
            
            if meta_proba[i] >= threshold:
                final_signal[i] = 1 if meta_proba[i] > 0.5 else -1  # Would need primary signal
        
        # Actually we need the primary signal too
        primary_signal, _ = self.meta_labeler.predict(X, return_meta_proba=True)
        
        # Apply regime-specific threshold to meta-proba
        for i in range(len(X)):
            state = states[i]
            regime_name = self.hmm.state_mapping.get(state, "neutral")
            threshold = self.regime_thresholds.get(regime_name, 0.55)
            
            if meta_proba[i] < threshold:
                primary_signal[i] = 0  # Filter out trade
        
        return primary_signal, meta_proba
    
    def evaluate(self, X: np.ndarray, prices: np.ndarray, df: pd.DataFrame) -> Dict:
        """Evaluate regime-filtered meta-labeling."""
        from institutional.core.high_performance import triple_barrier_labels_numba
        
        pip_size = 0.0001
        profit_target = self.meta_labeler.config.profit_target_pips * pip_size
        stop_loss = self.meta_labeler.config.stop_loss_pips * pip_size
        
        labels, _, _ = triple_barrier_labels_numba(
            prices, profit_target, stop_loss, self.meta_labeler.config.max_holding_bars
        )
        labels_shifted = np.roll(labels, -1)[:-1]
        y = labels_shifted + 1
        X_aligned = X[:-1]
        df_aligned = df.iloc[:-1]
        
        signal, meta_proba = self.predict(X_aligned, df_aligned)
        
        return {
            "accuracy": accuracy_score(y, signal + 1),
            "trade_fraction": (signal != 0).mean(),
            "meta_proba_mean": meta_proba.mean(),
            "regime_distribution": pd.Series(
                [self.hmm.state_mapping.get(s, "unknown") for s in self.hmm.predict(df_aligned)[0]]
            ).value_counts().to_dict()
        }


# =============================================================================
# Example Usage
# =============================================================================

if __name__ == "__main__":
    # Generate test data
    np.random.seed(42)
    n = 2000
    dates = pd.date_range("2024-01-01", periods=n, freq="1min")
    price = 1.0800 + np.cumsum(np.random.randn(n) * 0.0001)
    
    df = pd.DataFrame({
        "datetime": dates,
        "open": price,
        "high": price + np.abs(np.random.randn(n) * 0.00005),
        "low": price - np.abs(np.random.randn(n) * 0.00005),
        "close": price,
        "volume": np.random.randint(100, 1000, n),
    })
    
    # Test HMM
    print("Testing HMM...")
    hmm_config = HMMConfig(n_states=3)
    hmm_detector = HMMRegimeDetector(hmm_config)
    hmm_detector.fit(df)
    
    states, probs = hmm_detector.predict(df)
    print(f"States: {np.bincount(states)}")
    print(f"State mapping: {hmm_detector.state_mapping}")
    print(f"Characteristics: {hmm_detector.get_state_characteristics(df)}")
    
    # Test Meta-Labeling
    print("\nTesting Meta-Labeling...")
    meta_config = MetaLabelConfig(
        primary_model_type="lgbm",
        meta_model_type="calibrated_lr",
        prob_threshold=0.55
    )
    
    meta = MetaLabeler(meta_config)
    # Would need real data with enough samples
    # meta.fit(X[:-100], df["close"].values[:-100])