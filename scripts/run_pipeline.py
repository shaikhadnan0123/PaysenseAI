"""End-to-end training & MLOps CLI: generate data -> validate -> train Models A/B/C -> log to MLflow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics.payment_counting import compute_payment_counts
from src.config import load_config, resolve_path
from src.data.ingestion import load_transactions
from src.data.synthetic_generator import generate_synthetic_upi_transactions
from src.models.fraud_model import train_fraud_models
from src.models.prediction_model import train_forecast_models


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PaySense AI end-to-end training pipeline with MLflow.")
    parser.add_argument("--n-transactions", type=int, default=None, help="Override number of synthetic transactions")
    parser.add_argument("--n-days", type=int, default=None, help="Override number of days of history")
    parser.add_argument("--skip-mlflow", action="store_true", help="Disable MLflow tracking")
    args = parser.parse_args()

    cfg = load_config()
    gen_cfg = cfg["synthetic_data"]
    n_txns = args.n_transactions or int(gen_cfg["n_transactions"])
    n_days = args.n_days or int(gen_cfg["n_days"])

    print(f"[1/4] Generating synthetic UPI dataset ({n_txns} txns across {n_days} days)...")
    synth_df = generate_synthetic_upi_transactions(
        n_transactions=n_txns,
        n_days=n_days,
        n_users=int(gen_cfg["n_users"]),
        n_merchants=int(gen_cfg["n_merchants"]),
        fraud_rate=float(gen_cfg["fraud_rate"]),
        seed=int(gen_cfg["seed"]),
    )
    synth_path = resolve_path(cfg["paths"]["synthetic_data"])
    synth_path.parent.mkdir(parents=True, exist_ok=True)
    synth_df.to_csv(synth_path, index=False)

    print("[2/4] Validating dataset quality, PII safety, and payment counting reconciliation...")
    clean_df, report = load_transactions(synth_path, source_type="upi")
    if not report.passed:
        raise RuntimeError(f"Data quality check failed: {report.to_dict()}")
    counts = compute_payment_counts(clean_df)
    print(
        f"      Valid={report.valid_rows}, QualityScore={report.quality_score}/100, "
        f"Settled=₹{counts['total_settled_amount']:,.2f}, Reconciled={counts['reconciled']}"
    )

    log_mlflow = not args.skip_mlflow
    print(f"[3/4] Training Fraud Detection models (MLflow={log_mlflow})...")
    fraud_out = train_fraud_models(clean_df, cfg=cfg, log_to_mlflow=log_mlflow, save_artifacts=True)
    print(
        f"      Champion={fraud_out['champion_model']} (v{fraud_out['model_version']}), "
        f"PR-AUC={fraud_out['test_metrics']['pr_auc']}, F1={fraud_out['test_metrics']['f1']}, "
        f"Threshold={fraud_out['threshold']}"
    )

    print(f"[4/4] Training Payment Forecasting models (MLflow={log_mlflow})...")
    fc_out = train_forecast_models(clean_df, cfg=cfg, log_to_mlflow=log_mlflow, save_artifacts=True)
    print(
        f"      Volume Champion={fc_out['volume_champion']} ({json.dumps(fc_out['volume_metrics'])}), "
        f"Amount Champion={fc_out['amount_champion']} ({json.dumps(fc_out['amount_metrics'])})"
    )
    print("Pipeline completed successfully.")


if __name__ == "__main__":
    main()
