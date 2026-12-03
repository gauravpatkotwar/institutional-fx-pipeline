"""
Experiment Tracking & Orchestration
====================================
Integrates MLflow, Weights & Biases, Prefect, Dagster, Ray for:
- Experiment tracking & model registry
- Workflow orchestration & scheduling
- Distributed computing & hyperparameter tuning
- Automated retraining pipelines
"""

from __future__ import annotations

import os
import json
import pickle
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Any, Callable
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

try:
    import mlflow
    import mlflow.sklearn
    import mlflow.lightgbm
    import mlflow.xgboost
    import mlflow.pyfunc
    from mlflow.tracking import MlflowClient
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

try:
    import prefect
    from prefect import flow, task, get_run_logger
    from prefect.deployments import Deployment
    from prefect.server.schemas.schedules import CronSchedule
    HAS_PREFECT = True
except ImportError:
    HAS_PREFECT = False

try:
    import dagster
    from dagster import job, op, schedule, repository, Definitions
    from dagster._core.definitions.asset_key import AssetKey
    HAS_DAGSTER = True
except ImportError:
    HAS_DAGSTER = False

try:
    import ray
    from ray import tune
    from ray.tune.schedulers import ASHAScheduler, HyperBandScheduler
    from ray.tune.search.optuna import OptunaSearch
    from ray.air.integrations.mlflow import MLflowLoggerCallback
    HAS_RAY = True
except ImportError:
    HAS_RAY = False

import numpy as np
import pandas as pd


@dataclass
class MLflowConfig:
    """MLflow configuration."""
    tracking_uri: str = "file:./mlruns"
    experiment_name: str = "fx_institutional"
    artifact_location: str = None
    registry_uri: str = None


@dataclass
class WandbConfig:
    """Weights & Biases configuration."""
    project: str = "fx-institutional"
    entity: str = None
    tags: List[str] = None


@dataclass
class PrefectConfig:
    """Prefect configuration."""
    work_pool: str = "default-agent-pool"
    schedule_cron: str = "0 2 * * *"  # Daily at 2 AM


@dataclass
class RayConfig:
    """Ray configuration."""
    num_cpus: int = 4
    num_gpus: int = 0
    dashboard_port: int = 8265
    object_store_memory: int = 200 * 1024 * 1024  # 200MB


class MLflowTracker:
    """MLflow experiment tracking wrapper."""
    
    def __init__(self, config: MLflowConfig = None):
        self.config = config or MLflowConfig()
        
        if not HAS_MLFLOW:
            raise ImportError("mlflow not installed")
        
        mlflow.set_tracking_uri(self.config.tracking_uri)
        
        # Create or get experiment
        exp = mlflow.get_experiment_by_name(self.config.experiment_name)
        if exp is None:
            self.experiment_id = mlflow.create_experiment(
                self.config.experiment_name,
                artifact_location=self.config.artifact_location
            )
        else:
            self.experiment_id = exp.experiment_id
        
        self.client = MlflowClient()
        self.active_run = None
    
    def start_run(
        self,
        run_name: str = None,
        tags: Dict[str, str] = None,
        params: Dict[str, Any] = None
    ) -> "MLflowTracker":
        """Start MLflow run."""
        self.active_run = mlflow.start_run(
            experiment_id=self.experiment_id,
            run_name=run_name,
            tags=tags
        )
        
        if params:
            mlflow.log_params(params)
        
        return self
    
    def end_run(self):
        """End MLflow run."""
        mlflow.end_run()
        self.active_run = None
    
    def log_params(self, params: Dict[str, Any]):
        """Log parameters."""
        if self.active_run:
            mlflow.log_params(params)
    
    def log_metrics(self, metrics: Dict[str, float], step: int = None):
        """Log metrics."""
        if self.active_run:
            mlflow.log_metrics(metrics, step=step)
    
    def log_artifact(self, local_path: str, artifact_path: str = None):
        """Log artifact."""
        if self.active_run:
            mlflow.log_artifact(local_path, artifact_path)
    
    def log_model(
        self,
        model: Any,
        artifact_path: str,
        flavor: str = "sklearn",
        registered_model_name: str = None,
        signature: Any = None,
        input_example: Any = None
    ):
        """Log and optionally register model."""
        if not self.active_run:
            raise ValueError("No active run")
        
        if flavor == "sklearn":
            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path=artifact_path,
                registered_model_name=registered_model_name,
                signature=signature,
                input_example=input_example
            )
        elif flavor == "lightgbm":
            mlflow.lightgbm.log_model(
                lgb_model=model,
                artifact_path=artifact_path,
                registered_model_name=registered_model_name,
                signature=signature,
                input_example=input_example
            )
        elif flavor == "xgboost":
            mlflow.xgboost.log_model(
                xgb_model=model,
                artifact_path=artifact_path,
                registered_model_name=registered_model_name,
                signature=signature,
                input_example=input_example
            )
        else:
            mlflow.pyfunc.log_model(
                python_model=model,
                artifact_path=artifact_path,
                registered_model_name=registered_model_name,
                signature=signature,
                input_example=input_example
            )
    
    def log_metrics_dict(self, metrics: Dict[str, float], prefix: str = ""):
        """Log multiple metrics with prefix."""
        for k, v in metrics.items():
            key = f"{prefix}{k}" if prefix else k
            self.log_metrics({key: v})
    
    def get_best_run(
        self,
        metric: str = "accuracy",
        ascending: bool = False
    ) -> Optional[mlflow.entities.Run]:
        """Get best run by metric."""
        runs = self.client.search_runs(
            experiment_ids=[self.experiment_id],
            order_by=[f"metrics.{metric} {'ASC' if ascending else 'DESC'}"],
            max_results=1
        )
        return runs[0] if runs else None
    
    def load_model(self, model_uri: str) -> Any:
        """Load model from MLflow."""
        return mlflow.pyfunc.load_model(model_uri)
    
    def transition_model_stage(
        self,
        model_name: str,
        version: int,
        stage: str  # "Staging", "Production", "Archived"
    ):
        """Transition model version to stage."""
        self.client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage=stage
        )


class WandbTracker:
    """Weights & Biases experiment tracking."""
    
    def __init__(self, config: WandbConfig = None):
        self.config = config or WandbConfig()
        
        if not HAS_WANDB:
            raise ImportError("wandb not installed")
        
        wandb.init(
            project=self.config.project,
            entity=self.config.entity,
            tags=self.config.tags or [],
            config={}
        )
        self.run = wandb.run
    
    def log_config(self, config: Dict):
        """Log configuration."""
        wandb.config.update(config)
    
    def log_metrics(self, metrics: Dict[str, float], step: int = None):
        """Log metrics."""
        wandb.log(metrics, step=step)
    
    def log_artifact(self, file_path: str, name: str = None):
        """Log artifact."""
        artifact = wandb.Artifact(name or Path(file_path).stem, type="file")
        artifact.add_file(file_path)
        wandb.log_artifact(artifact)
    
    def log_model(self, model: Any, name: str = "model"):
        """Log model artifact."""
        # Save locally then log
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            joblib.dump(model, f.name)
            self.log_artifact(f.name, name)
            os.unlink(f.name)
    
    def watch_model(self, model: Any, log_freq: int = 100):
        """Watch model gradients (for PyTorch)."""
        try:
            wandb.watch(model, log_freq=log_freq)
        except:
            pass
    
    def finish(self):
        """Finish run."""
        wandb.finish()


class ExperimentTracker:
    """Unified experiment tracker supporting MLflow and W&B."""
    
    def __init__(
        self,
        mlflow_config: MLflowConfig = None,
        wandb_config: WandbConfig = None,
        use_mlflow: bool = True,
        use_wandb: bool = False
    ):
        self.use_mlflow = use_mlflow and HAS_MLFLOW
        self.use_wandb = use_wandb and HAS_WANDB
        
        if self.use_mlflow:
            self.mlflow = MLflowTracker(mlflow_config)
        
        if self.use_wandb:
            self.wandb = WandbTracker(wandb_config)
        
        self.current_experiment = None
    
    def start_experiment(
        self,
        name: str,
        params: Dict = None,
        tags: Dict = None
    ):
        """Start experiment run."""
        if self.use_mlflow:
            self.mlflow.start_run(run_name=name, tags=tags, params=params)
        
        if self.use_wandb:
            self.wandb.run = wandb.init(
                project=self.wandb.config.project,
                name=name,
                config=params,
                tags=tags
            )
    
    def log_params(self, params: Dict):
        if self.use_mlflow:
            self.mlflow.log_params(params)
        if self.use_wandb:
            self.wandb.log_config(params)
    
    def log_metrics(self, metrics: Dict, step: int = None):
        if self.use_mlflow:
            self.mlflow.log_metrics(metrics, step)
        if self.use_wandb:
            self.wandb.log_metrics(metrics, step)
    
    def log_model(self, model: Any, path: str = "model", flavor: str = "sklearn"):
        if self.use_mlflow:
            self.mlflow.log_model(model, path, flavor)
        if self.use_wandb:
            self.wandb.log_model(model, path)
    
    def log_artifact(self, path: str, artifact_path: str = None):
        if self.use_mlflow:
            self.mlflow.log_artifact(path, artifact_path)
        if self.use_wandb:
            self.wandb.log_artifact(path)
    
    def end_experiment(self):
        if self.use_mlflow:
            self.mlflow.end_run()
        if self.use_wandb:
            self.wandb.finish()


# =============================================================================
# Prefect Workflow Orchestration
# =============================================================================

def create_prefect_flow(
    name: str = "fx_pipeline",
    schedule: str = None
):
    """Create a Prefect flow for the FX pipeline."""
    
    if not HAS_PREFECT:
        raise ImportError("prefect not installed")
    
    @flow(name=name)
    def fx_pipeline_flow(
        symbols: List[str] = ["EUR/USD", "GBP/USD"],
        start_date: str = "2024-01-01",
        end_date: str = None,
        model_types: List[str] = ["lgbm"],
        output_dir: str = "output"
    ):
        """Main FX pipeline flow."""
        logger = get_run_logger()
        logger.info(f"Starting FX pipeline for {symbols}")
        
        # This would call the actual pipeline
        results = {}
        for symbol in symbols:
            logger.info(f"Processing {symbol}")
            # results[symbol] = run_pair_pipeline(symbol, ...)
        
        logger.info("Pipeline completed")
        return results
    
    if schedule:
        fx_pipeline_flow.serve(
            name=f"{name}-deployment",
            cron=schedule
        )
    
    return fx_pipeline_flow


@task
def ingest_data_task(symbol: str, start_date: str, end_date: str = None):
    """Prefect task for data ingestion."""
    logger = get_run_logger()
    logger.info(f"Ingesting {symbol} from {start_date}")
    # Implementation here
    return {"symbol": symbol, "status": "completed"}


@task
def feature_engineering_task(symbol: str, data_path: str):
    """Prefect task for feature engineering."""
    logger = get_run_logger()
    logger.info(f"Engineering features for {symbol}")
    return {"symbol": symbol, "status": "completed"}


@task
def train_model_task(symbol: str, features_path: str):
    """Prefect task for model training."""
    logger = get_run_logger()
    logger.info(f"Training model for {symbol}")
    return {"symbol": symbol, "status": "completed"}


@task
def backtest_task(symbol: str, model_path: str):
    """Prefect task for backtesting."""
    logger = get_run_logger()
    logger.info(f"Backtesting {symbol}")
    return {"symbol": symbol, "status": "completed"}


# =============================================================================
# Dagster Orchestration
# =============================================================================

def create_dagster_jobs():
    """Create Dagster jobs for FX pipeline."""
    
    if not HAS_DAGSTER:
        raise ImportError("dagster not installed")
    
    @op
    def ingest_data(context, symbol: str) -> dict:
        """Ingest data for a symbol."""
        context.log.info(f"Ingesting {symbol}")
        # Implementation
        return {"symbol": symbol, "status": "completed"}
    
    @op
    def feature_engineering(context, ingest_result: dict) -> dict:
        """Feature engineering."""
        context.log.info(f"Feature engineering for {ingest_result['symbol']}")
        return {**ingest_result, "features": "completed"}
    
    @op
    def train_model(context, feature_result: dict) -> dict:
        """Train model."""
        context.log.info(f"Training model for {feature_result['symbol']}")
        return {**feature_result, "model": "completed"}
    
    @op
    def backtest(context, model_result: dict) -> dict:
        """Backtest model."""
        context.log.info(f"Backtesting {model_result['symbol']}")
        return {**model_result, "backtest": "completed"}
    
    @job
    def fx_pipeline_job():
        result = ingest_data()
        result = feature_engineering(result)
        result = train_model(result)
        result = backtest(result)
    
    @schedule(
        cron_schedule="0 2 * * *",
        job=fx_pipeline_job,
        execution_timezone="UTC"
    )
    def daily_fx_schedule():
        return {"symbol": "EUR/USD"}
    
    return Definitions(
        jobs=[fx_pipeline_job],
        schedules=[daily_fx_schedule]
    )


# =============================================================================
# Ray Distributed Computing
# =============================================================================

class RayDistributedPipeline:
    """Ray-based distributed pipeline for parallel pair processing."""
    
    def __init__(self, config: RayConfig = None):
        self.config = config or RayConfig()
        
        if not HAS_RAY:
            raise ImportError("ray not installed")
        
        # Initialize Ray
        if not ray.is_initialized():
            ray.init(
                num_cpus=self.config.num_cpus,
                num_gpus=self.config.num_gpus,
                dashboard_port=self.config.dashboard_port,
                object_store_memory=self.config.object_store_memory,
                ignore_reinit_error=True
            )
    
    def run_optuna_tuning(
        self,
        objective_fn: Callable,
        search_space: Dict,
        n_trials: int = 100,
        metric: str = "accuracy",
        mode: str = "max"
    ) -> Dict:
        """Run distributed Optuna tuning with Ray."""
        
        # Optuna search algorithm
        search_alg = OptunaSearch(metric=metric, mode=mode)
        
        # Scheduler
        scheduler = ASHAScheduler(
            metric=metric,
            mode=mode,
            max_t=100,
            grace_period=10,
            reduction_factor=3
        )
        
        # Run tuning
        analysis = tune.run(
            objective_fn,
            config=search_space,
            num_samples=n_trials,
            search_alg=search_alg,
            scheduler=scheduler,
            resources_per_trial={"cpu": 1, "gpu": 0},
            verbose=1
        )
        
        return analysis.best_config
    
    def run_parallel_backtest(
        self,
        backtest_fn: Callable,
        pairs_data: Dict[str, pd.DataFrame],
        num_workers: int = 4
    ) -> Dict[str, Any]:
        """Run backtests in parallel across pairs."""
        
        @ray.remote
        def remote_backtest(symbol: str, df: pd.DataFrame):
            return backtest_fn(symbol, df)
        
        futures = [
            remote_backtest.remote(symbol, df)
            for symbol, df in pairs_data.items()
        ]
        
        results = ray.get(futures)
        return dict(results)
    
    def run_parallel_training(
        self,
        train_fn: Callable,
        pairs_data: Dict[str, Tuple[np.ndarray, np.ndarray]],
        num_workers: int = 4
    ) -> Dict[str, Any]:
        """Run model training in parallel."""
        
        @ray.remote
        def remote_train(symbol: str, X: np.ndarray, y: np.ndarray):
            return train_fn(symbol, X, y)
        
        futures = [
            remote_train.remote(symbol, X, y)
            for symbol, (X, y) in pairs_data.items()
        ]
        
        results = ray.get(futures)
        return dict(results)
    
    def shutdown(self):
        """Shutdown Ray."""
        ray.shutdown()


# =============================================================================
# Automated Retraining Pipeline
# =============================================================================

class AutoRetrainingPipeline:
    """
    Automated retraining pipeline with:
    - Performance monitoring
    - Drift detection
    - Scheduled retraining
    - A/B testing
    """
    
    def __init__(
        self,
        tracker: ExperimentTracker,
        mlflow_config: MLflowConfig = None,
        performance_threshold: float = 0.05,  # 5% degradation
        check_frequency: str = "weekly"
    ):
        self.tracker = tracker
        self.mlflow_config = mlflow_config or MLflowConfig()
        self.performance_threshold = performance_threshold
        self.check_frequency = check_frequency
        self.mlflow_client = MlflowClient() if HAS_MLFLOW else None
    
    def check_model_performance(
        self,
        model_name: str,
        current_performance: float,
        metric: str = "accuracy"
    ) -> bool:
        """Check if model performance has degraded."""
        # Get production model performance from MLflow
        try:
            model_versions = self.mlflow_client.search_model_versions(f"name='{model_name}'")
            prod_version = next((v for v in model_versions if v.current_stage == "Production"), None)
            
            if prod_version:
                run = self.mlflow_client.get_run(prod_version.run_id)
                prod_metric = run.data.metrics.get(metric, 0)
                
                degradation = (prod_metric - current_performance) / prod_metric
                return degradation > self.performance_threshold
        except:
            pass
        
        return False
    
    def trigger_retraining(
        self,
        symbol: str,
        reason: str = "performance_degradation"
    ):
        """Trigger retraining via Prefect/Dagster."""
        # This would trigger a Prefect deployment or Dagster run
        pass
    
    def register_new_model(
        self,
        model: Any,
        model_name: str,
        metrics: Dict[str, float],
        params: Dict,
        run_id: str = None
    ) -> str:
        """Register new model version in MLflow."""
        if not HAS_MLFLOW:
            return ""
        
        with mlflow.start_run(run_id=run_id) as run:
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            
            # Log model
            mlflow.sklearn.log_model(
                model,
                "model",
                registered_model_name=model_name
            )
            
            return run.info.run_id
    
    def promote_to_production(self, model_name: str, version: int):
        """Promote model version to production."""
        if self.mlflow_client:
            self.mlflow_client.transition_model_version_stage(
                name=model_name,
                version=version,
                stage="Production"
            )
    
    def run_ab_test(
        self,
        model_a_name: str,
        model_b_name: str,
        traffic_split: float = 0.5
    ) -> Dict:
        """Run A/B test between model versions."""
        # This would route traffic and collect metrics
        # Placeholder for A/B testing logic
        return {
            "model_a": model_a_name,
            "model_b": model_b_name,
            "traffic_split": traffic_split,
            "status": "running"
        }


# =============================================================================
# Unified Pipeline Orchestrator
# =============================================================================

class PipelineOrchestrator:
    """
    Master orchestrator combining all components:
    - Experiment tracking (MLflow + W&B)
    - Workflow orchestration (Prefect/Dagster)
    - Distributed computing (Ray)
    - Automated retraining
    """
    
    def __init__(
        self,
        experiment_name: str = "fx_institutional",
        use_mlflow: bool = True,
        use_wandb: bool = False,
        use_prefect: bool = True,
        use_dagster: bool = False,
        use_ray: bool = True,
        auto_retrain: bool = True
    ):
        # Experiment tracking
        self.tracker = ExperimentTracker(
            mlflow_config=MLflowConfig(experiment_name=experiment_name),
            use_mlflow=use_mlflow,
            use_wandb=use_wandb
        )
        
        # Distributed computing
        self.ray = RayDistributedPipeline() if use_ray and HAS_RAY else None
        
        # Auto-retraining
        self.auto_retrain = AutoRetrainingPipeline(self.tracker) if auto_retrain else None
        
        # Store configs
        self.config = {
            "experiment_name": experiment_name,
            "use_mlflow": use_mlflow,
            "use_wandb": use_wandb,
            "use_prefect": use_prefect,
            "use_dagster": use_dagster,
            "use_ray": use_ray,
            "auto_retrain": auto_retrain
        }
    
    def run_pair_pipeline(
        self,
        symbol: str,
        data: pd.DataFrame,
        model_types: List[str] = ["lgbm"],
        params: Dict = None
    ) -> Dict:
        """Run complete pipeline for a single pair with tracking."""
        
        # Start experiment
        run_name = f"{symbol}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.tracker.start_experiment(run_name, params=params, tags={"symbol": symbol})
        
        try:
            # Log params
            self.tracker.log_params(params or {})
            self.tracker.log_params({"symbol": symbol, "n_bars": len(data)})
            
            # Run pipeline (placeholder - would call actual pipeline)
            results = {
                "symbol": symbol,
                "status": "completed",
                "metrics": {"accuracy": 0.5}  # placeholder
            }
            
            # Log metrics
            self.tracker.log_metrics(results.get("metrics", {}))
            
            # Log model
            # self.tracker.log_model(model, f"model_{symbol}")
            
            return results
            
        except Exception as e:
            self.tracker.log_metrics({"error": 1})
            raise
        finally:
            self.tracker.end_experiment()
    
    def run_parallel_pairs(
        self,
        pairs_data: Dict[str, pd.DataFrame],
        model_types: List[str] = ["lgbm"],
        max_workers: int = 4
    ) -> Dict[str, Dict]:
        """Run pipeline for multiple pairs in parallel using Ray."""
        
        if self.ray:
            @ray.remote
            def remote_pipeline(symbol: str, df: pd.DataFrame):
                # This would run the full pipeline
                return {"symbol": symbol, "status": "completed"}
            
            futures = [
                remote_pipeline.remote(sym, df)
                for sym, df in pairs_data.items()
            ]
            
            results = ray.get(futures)
            return dict(results)
        else:
            # Sequential fallback
            results = {}
            for symbol, df in pairs_data.items():
                results[symbol] = self.run_pair_pipeline(symbol, df, model_types)
            return results
    
    def shutdown(self):
        """Shutdown all components."""
        if self.ray:
            self.ray.shutdown()
        self.tracker.end_experiment()


# =============================================================================
# Example Usage
# =============================================================================

if __name__ == "__main__":
    # Test MLflow
    if HAS_MLFLOW:
        tracker = ExperimentTracker(use_mlflow=True, use_wandb=False)
        tracker.start_experiment("test_run", params={"lr": 0.01})
        tracker.log_metrics({"accuracy": 0.85, "loss": 0.3})
        tracker.end_experiment()
        print("MLflow test passed")
    
    # Test Ray
    if HAS_RAY:
        ray.init(num_cpus=2, ignore_reinit_error=True)
        
        @ray.remote
        def f(x):
            return x * 2
        
        results = ray.get([f.remote(i) for i in range(5)])
        print(f"Ray test: {results}")
        ray.shutdown()