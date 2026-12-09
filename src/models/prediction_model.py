"""Model B (Part 2): Daily UPI payment volume & amount forecasting with MLflow tracking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
from lightgbm import LGBMRegressor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from xgboost import XGBRegressor

from src.config import load_config, resolve_path
from src.features.feature_engineering import (
    INDIAN_FIXED_HOLIDAYS,
    aggregate_daily_payments,
    build_forecast_features,
)
from src.models.mlflow_utils import (
    configure_mlflow,
    log_figure_artifact,
    register_champion_model,
    safe_log_sklearn_model,
)


def _compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.maximum(np.asarray(y_pred, dtype=float), 0.0)
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(root_mean_squared_error(yt, yp))
    non_zero = yt > 0
    if np.any(non_zero):
        mape = float(np.mean(np.abs((yt[non_zero] - yp[non_zero]) / yt[non_zero])) * 100.0)
    else:
        mape = 0.0
    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape": round(mape, 2),
    }


def _recursive_tree_forecast(
    model: Any,
    history_dates: list[pd.Timestamp],
    history_values: list[float],
    horizon: int,
    lags: tuple[int, ...],
    rolling_windows: tuple[int, ...],
    feature_cols: list[str],
) -> list[float]:
    """Predict horizon steps forward recursively without future leakage."""
    vals = list(history_values)
    dates = list(history_dates)
    preds: list[float] = []
    start_trend = len(vals)

    for step in range(horizon):
        next_date = dates[-1] + pd.Timedelta(days=1)
        row: dict[str, float] = {}
        for lag in lags:
            row[f"lag_{lag}"] = float(vals[-lag]) if len(vals) >= lag else float(np.mean(vals))
        for win in rolling_windows:
            row[f"roll_mean_{win}"] = float(np.mean(vals[-win:]))
        row["roll_std_7"] = float(np.std(vals[-7:], ddof=1)) if len(vals) >= 2 else 0.0
        dow = int(next_date.dayofweek)
        dom = int(next_date.day)
        month = int(next_date.month)
        row["day_of_week"] = float(dow)
        row["day_of_month"] = float(dom)
        row["month"] = float(month)
        row["is_weekend"] = float(int(dow >= 5))
        row["is_payday_window"] = float(int(1 <= dom <= 7))
        row["is_holiday"] = float(int((month, dom) in INDIAN_FIXED_HOLIDAYS))
        row["dow_sin"] = float(np.sin(2 * np.pi * dow / 7.0))
        row["dow_cos"] = float(np.cos(2 * np.pi * dow / 7.0))
        row["trend_idx"] = float(start_trend + step)

        X_next = pd.DataFrame([row])[feature_cols]
        pred = max(0.0, float(model.predict(X_next)[0]))
        preds.append(pred)
        vals.append(pred)
        dates.append(next_date)

    return preds


def _fit_seasonal_holt_winters(series: np.ndarray) -> Any:
    """Fit additive Holt-Winters weekly seasonality model with safe fallback."""
    if len(series) >= 14:
        try:
            return ExponentialSmoothing(
                series,
                trend="add",
                seasonal="add",
                seasonal_periods=7,
                initialization_method="estimated",
            ).fit(optimized=True)
        except Exception:
            pass
    if len(series) >= 4:
        try:
            return ExponentialSmoothing(series, trend="add", initialization_method="estimated").fit()
        except Exception:
            pass
    return None


def _create_forecast_figure(
    train_dates: pd.Series,
    train_vals: np.ndarray,
    test_dates: pd.Series,
    test_vals: np.ndarray,
    preds: np.ndarray,
    target_col: str,
    model_name: str,
    metrics: dict[str, float],
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(train_dates.tail(35), train_vals[-35:], label="Train (Recent)", color="#64748b", lw=1.8)
    ax.plot(test_dates, test_vals, label="Actual (Test)", color="#10b981", lw=2.2, marker="o", ms=4)
    ax.plot(test_dates, preds, label=f"{model_name} Forecast", color="#38bdf8", lw=2.2, ls="--", marker="x", ms=5)
    ax.set_title(f"{target_col} — {model_name} (RMSE={metrics['rmse']}, MAPE={metrics['mape']}%)")
    ax.set_ylabel(target_col)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def _train_target_models(
    daily_df: pd.DataFrame,
    target_col: str,
    test_days: int,
    lags: tuple[int, ...],
    rolling_windows: tuple[int, ...],
    experiment_name: str,
    registered_name: str,
    plot_dir: Path,
    log_to_mlflow: bool,
    mlflow_client: Any,
) -> dict[str, Any]:
    """Compare Moving Average, Holt-Winters Seasonal, XGBoost, and LightGBM for a single target."""
    feat_df, feature_cols = build_forecast_features(
        daily_df,
        target_col=target_col,
        lags=lags,
        rolling_windows=rolling_windows,
    )
    total_days = len(feat_df)
    actual_test_days = max(3, min(test_days, max(total_days // 4, 3)))
    split_idx = total_days - actual_test_days

    train_full = feat_df.iloc[:split_idx].copy()
    test_df = feat_df.iloc[split_idx:].copy()

    y_train_series = train_full[target_col].to_numpy(dtype=float)
    y_test = test_df[target_col].to_numpy(dtype=float)

    # Drop warm-up rows with NaN lags for supervised tree training
    valid_train = train_full.dropna(subset=feature_cols).copy()
    if len(valid_train) < 5:
        valid_train = train_full.bfill().fillna(0.0).copy()

    X_train_tree = valid_train[feature_cols]
    y_train_tree = valid_train[target_col].to_numpy(dtype=float)

    train_dates_list = list(pd.to_datetime(train_full["date"]))
    train_vals_list = list(y_train_series)

    # 1. Moving Average (7-day)
    ma_val = float(np.mean(y_train_series[-7:])) if len(y_train_series) else 0.0
    ma_preds = np.full(actual_test_days, max(0.0, ma_val), dtype=float)

    # 2. Seasonal Holt-Winters
    hw_fit = _fit_seasonal_holt_winters(y_train_series)
    if hw_fit is not None:
        hw_preds = np.maximum(np.asarray(hw_fit.forecast(actual_test_days), dtype=float), 0.0)
    else:
        hw_preds = ma_preds.copy()

    # 3. XGBoost Regressor
    xgb_reg = XGBRegressor(
        n_estimators=160,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        n_jobs=4,
    )
    xgb_reg.fit(X_train_tree, y_train_tree)
    xgb_preds = np.asarray(
        _recursive_tree_forecast(
            xgb_reg, train_dates_list, train_vals_list, actual_test_days, lags, rolling_windows, feature_cols
        ),
        dtype=float,
    )

    # 4. LightGBM Regressor
    lgbm_reg = LGBMRegressor(
        n_estimators=160,
        max_depth=4,
        learning_rate=0.06,
        num_leaves=15,
        min_child_samples=5,
        subsample=0.85,
        random_state=42,
        verbose=-1,
    )
    lgbm_reg.fit(X_train_tree, y_train_tree)
    lgbm_preds = np.asarray(
        _recursive_tree_forecast(
            lgbm_reg, train_dates_list, train_vals_list, actual_test_days, lags, rolling_windows, feature_cols
        ),
        dtype=float,
    )

    candidate_evals: list[tuple[str, np.ndarray, Any, dict[str, Any]]] = [
        ("MovingAverage7D", ma_preds, None, {"window": 7}),
        ("SeasonalHoltWinters", hw_preds, hw_fit, {"seasonal_periods": 7, "trend": "add"}),
        ("XGBoostRegressor", xgb_preds, xgb_reg, {"n_estimators": 160, "max_depth": 4, "learning_rate": 0.06}),
        ("LightGBMRegressor", lgbm_preds, lgbm_reg, {"n_estimators": 160, "num_leaves": 15, "learning_rate": 0.06}),
    ]

    comparison: list[dict[str, Any]] = []
    run_ids: dict[str, str | None] = {}
    for model_name, preds, fitted_obj, params in candidate_evals:
        metrics = _compute_regression_metrics(y_test, preds)
        run_id: str | None = None
        if log_to_mlflow:
            with mlflow.start_run(run_name=f"{target_col}_{model_name}") as run:
                run_id = run.info.run_id
                mlflow.set_tags({"pipeline": "payment_forecasting", "target": target_col, "direction": "upi"})
                mlflow.log_params(
                    {
                        **params,
                        "target": target_col,
                        "train_days": len(train_full),
                        "test_days": actual_test_days,
                    }
                )
                mlflow.log_metrics(
                    {
                        "test_mae": metrics["mae"],
                        "test_rmse": metrics["rmse"],
                        "test_mape": metrics["mape"],
                    }
                )
                fig = _create_forecast_figure(
                    train_full["date"],
                    y_train_series,
                    test_df["date"],
                    y_test,
                    preds,
                    target_col,
                    model_name,
                    metrics,
                )
                log_figure_artifact(fig, f"forecast_{target_col}_{model_name.lower()}.png", plot_dir)
                plt.close(fig)

        run_ids[model_name] = run_id
        comparison.append({"model_name": model_name, "run_id": run_id, **metrics})

    # Select champion by lowest test RMSE (among ML & statistical models; fallback to MA if equal)
    champion_row = min(comparison, key=lambda r: (r["rmse"], r["mae"]))
    champion_name = champion_row["model_name"]

    # Refit champion on FULL daily history for forward forecasting
    full_valid = feat_df.dropna(subset=feature_cols).copy()
    if len(full_valid) < 5:
        full_valid = feat_df.bfill().fillna(0.0).copy()
    full_series = feat_df[target_col].to_numpy(dtype=float)

    champion_model: Any = None
    if champion_name == "XGBoostRegressor":
        champion_model = XGBRegressor(
            n_estimators=160,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            n_jobs=4,
        )
        champion_model.fit(full_valid[feature_cols], full_valid[target_col].to_numpy(dtype=float))
    elif champion_name == "LightGBMRegressor":
        champion_model = LGBMRegressor(
            n_estimators=160,
            max_depth=4,
            learning_rate=0.06,
            num_leaves=15,
            min_child_samples=5,
            subsample=0.85,
            random_state=42,
            verbose=-1,
        )
        champion_model.fit(full_valid[feature_cols], full_valid[target_col].to_numpy(dtype=float))
    elif champion_name == "SeasonalHoltWinters":
        champion_model = _fit_seasonal_holt_winters(full_series)
    else:
        champion_model = {"ma_7": float(np.mean(full_series[-7:]))}

    # Log refitted champion artifact & register in MLflow Model Registry
    champion_run_id: str | None = run_ids.get(champion_name)
    registered_version: str | None = None
    if log_to_mlflow and champion_name in {"XGBoostRegressor", "LightGBMRegressor"}:
        with mlflow.start_run(run_name=f"{target_col}_CHAMPION_{champion_name}") as run:
            champion_run_id = run.info.run_id
            mlflow.set_tags({"pipeline": "payment_forecasting", "target": target_col, "champion": "true"})
            mlflow.log_params({"algorithm": champion_name, "target": target_col, "history_days": len(feat_df)})
            mlflow.log_metrics(
                {
                    "test_mae": champion_row["mae"],
                    "test_rmse": champion_row["rmse"],
                    "test_mape": champion_row["mape"],
                }
            )
            model_uri = safe_log_sklearn_model(
                champion_model,
                artifact_name="model",
                input_example=full_valid[feature_cols].head(3),
                predictions_example=champion_model.predict(full_valid[feature_cols].head(3)),
            )
            registered_version = register_champion_model(
                client=mlflow_client,
                run_id=champion_run_id,
                artifact_path="model",
                registered_name=registered_name,
                tags={"algorithm": champion_name, "target": target_col, "test_rmse": str(champion_row["rmse"])},
                model_uri=model_uri,
            )

    return {
        "target": target_col,
        "model_name": champion_name,
        "model_object": champion_model,
        "feature_cols": feature_cols,
        "lags": lags,
        "rolling_windows": rolling_windows,
        "mlflow_run_id": champion_run_id,
        "model_version": registered_version,
        "champion_metrics": {k: champion_row[k] for k in ("mae", "rmse", "mape")},
        "comparison": comparison,
    }


def train_forecast_models(
    df: pd.DataFrame,
    cfg: dict[str, Any] | None = None,
    log_to_mlflow: bool = True,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Train daily UPI payment count and payment amount forecasters with MLflow tracking."""
    config = cfg or load_config()
    fc_cfg = config["forecast_model"]
    test_days = int(fc_cfg.get("test_days", 14))
    lags = tuple(int(x) for x in fc_cfg.get("lag_days", [1, 2, 3, 7, 14]))
    rolling_windows = tuple(int(x) for x in fc_cfg.get("rolling_windows", [3, 7, 14, 30]))

    daily = aggregate_daily_payments(df, status_filter="SUCCESS")
    if len(daily) < 10:
        raise ValueError(f"Need at least 10 daily periods for forecasting; got {len(daily)}.")

    mlflow_client = None
    if log_to_mlflow:
        _, mlflow_client = configure_mlflow(config["mlflow"]["forecast_experiment"], config)

    artifacts_dir = resolve_path(config["paths"]["artifacts_dir"])
    plot_dir = artifacts_dir / "plots"

    vol_result = _train_target_models(
        daily_df=daily,
        target_col="transaction_count",
        test_days=test_days,
        lags=lags,
        rolling_windows=rolling_windows,
        experiment_name=config["mlflow"]["forecast_experiment"],
        registered_name=config["mlflow"]["registered_volume_model"],
        plot_dir=plot_dir,
        log_to_mlflow=log_to_mlflow,
        mlflow_client=mlflow_client,
    )

    amt_result = _train_target_models(
        daily_df=daily,
        target_col="total_amount",
        test_days=test_days,
        lags=lags,
        rolling_windows=rolling_windows,
        experiment_name=config["mlflow"]["forecast_experiment"],
        registered_name=config["mlflow"]["registered_amount_model"],
        plot_dir=plot_dir,
        log_to_mlflow=log_to_mlflow,
        mlflow_client=mlflow_client,
    )

    bundle = {
        "daily_history": daily,
        "targets": {
            "transaction_count": vol_result,
            "total_amount": amt_result,
        },
    }

    artifact_path: Path | None = None
    if save_artifacts:
        artifact_path = resolve_path(config["paths"]["forecast_model_artifact"])
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, artifact_path)

    return {
        "volume_champion": vol_result["model_name"],
        "volume_metrics": vol_result["champion_metrics"],
        "amount_champion": amt_result["model_name"],
        "amount_metrics": amt_result["champion_metrics"],
        "artifact_path": str(artifact_path) if artifact_path else None,
        "bundle": bundle,
    }


def load_forecast_bundle(path: str | Path | None = None) -> dict[str, Any]:
    """Load persisted forecasting bundle from disk."""
    cfg = load_config()
    src_path = Path(path) if path else resolve_path(cfg["paths"]["forecast_model_artifact"])
    if not src_path.exists():
        raise FileNotFoundError(f"Forecast model bundle not found at {src_path}")
    return joblib.load(src_path)


def predict_future_payments(
    bundle: dict[str, Any],
    target: str = "transaction_count",
    horizon_days: int = 7,
) -> dict[str, Any]:
    """Generate multi-day forward forecasts for daily transaction count or settled amount."""
    if target not in bundle.get("targets", {}):
        raise ValueError(f"Unknown forecast target '{target}'.")

    daily: pd.DataFrame = bundle["daily_history"].copy()
    daily["date"] = pd.to_datetime(daily["date"])
    target_info = bundle["targets"][target]
    model_name = target_info["model_name"]
    model_obj = target_info["model_object"]

    history_dates = list(daily["date"])
    history_vals = list(daily[target].astype(float))

    if model_name in {"XGBoostRegressor", "LightGBMRegressor"}:
        preds = _recursive_tree_forecast(
            model_obj,
            history_dates=history_dates,
            history_values=history_vals,
            horizon=horizon_days,
            lags=tuple(target_info["lags"]),
            rolling_windows=tuple(target_info["rolling_windows"]),
            feature_cols=list(target_info["feature_cols"]),
        )
    elif model_name == "SeasonalHoltWinters" and model_obj is not None and hasattr(model_obj, "forecast"):
        preds = [max(0.0, float(v)) for v in model_obj.forecast(horizon_days)]
    else:
        ma_val = float(np.mean(history_vals[-7:])) if history_vals else 0.0
        preds = [max(0.0, ma_val)] * horizon_days

    last_date = history_dates[-1]
    future_rows = [
        {
            "date": (last_date + pd.Timedelta(days=i + 1)).strftime("%Y-%m-%d"),
            "predicted_value": round(float(val), 2),
        }
        for i, val in enumerate(preds)
    ]

    history_rows = [
        {
            "date": dt.strftime("%Y-%m-%d"),
            "actual": round(float(val), 2),
        }
        for dt, val in zip(history_dates[-45:], history_vals[-45:])
    ]

    return {
        "target": target,
        "model_name": model_name,
        "model_version": target_info.get("model_version"),
        "mlflow_run_id": target_info.get("mlflow_run_id"),
        "horizon_days": horizon_days,
        "champion_metrics": target_info.get("champion_metrics", {}),
        "model_comparison": target_info.get("comparison", []),
        "history": history_rows,
        "predictions": future_rows,
        "total_predicted": round(float(sum(preds)), 2),
    }
