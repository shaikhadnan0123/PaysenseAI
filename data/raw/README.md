# External & Raw Datasets Guide

PaySense AI separates **real/external datasets** (never committed to Git) from the **end-to-end synthetic UPI dataset** generated locally in `data/synthetic/upi_transactions.csv`.

## Recommended Reference Datasets

1. **Indian Banking Transactions 2019–2024 (Kaggle)**
   - Reported size: ~550,000 transactions across UPI, NEFT, RTGS, and IMPS with an `is_fraud` label.
   - Place downloaded CSV here as `data/raw/indian_banking_transactions.csv`.
   - Use `src.data.ingestion.load_transactions(..., source_type="indian_banking")` to map columns into the unified PaySense UPI schema.

2. **PaySim Mobile Money Fraud Detection (Kaggle)**
   - ~6.3M simulated mobile-money transactions (`CASH_OUT`, `TRANSFER`, `PAYMENT`, etc.).
   - Supplementary benchmark for highly imbalanced fraud classifiers — **not** Indian UPI data.
   - Place downloaded CSV here as `data/raw/paysim.csv` and pass `source_type="paysim"`.

3. **NPCI UPI Product Statistics**
   - Official aggregate monthly UPI transaction volume and value (`https://www.npci.org.in/product/upi/product-statistics`).
   - Aggregate market figures only (not transaction-level records). Useful for validating macro seasonality and monthly trend calibration.

> **Privacy & Provenance Rule**: Never store real UPI IDs, UPI PINs, OTPs, passwords, or full bank account numbers here. Verify dataset provenance and fraud-label definitions before treating any public label as verified real-world fraud.
