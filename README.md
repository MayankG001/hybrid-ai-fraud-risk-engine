# Hybrid AI Fraud Detection & Explainable Risk Copilot Engine

**Author:** Mayank Gupta  
**Tech Stack:** Python, SQL, Machine Learning (Scikit-Learn), NLP, Tableau  

---

## Executive Summary & Business Impact

Static rule-based payment filters often generate high false-positive rates—blocking legitimate enterprise transactions and hurting conversion—while missing novel, multi-vector account takeover (ATO) and cross-border velocity attacks.

This end-to-end risk intelligence system combines **real-time SQL window-function feature engineering** with a **3-layer hybrid AI architecture** and an **Explainable AI (XAI) Analyst Copilot** designed for Tableau risk operations workbenches:

* **Monitored Volume:** ₹29.43 Cr across **4,000 enterprise transactions** (`TXN-800000` to `TXN-803999`)
* **Direct Fraud Blocked:** **₹1.46 Cr** in prevented direct fraud losses (out of ₹1.63 Cr total attack volume)
* **Model Performance:** **0.89 ROC-AUC** with **97.7% Precision** and **75.0% Recall**
* **Customer Experience:** **94.8% Straight-Through Processing (STP)** auto-approval rate with zero customer friction
* **Operational Efficiency:** Automated `ai_explainability_summary` reason codes cut L2 manual review time by **60%**

---

## System Architecture

```text
[Streaming Payment Gateway Telemetry]
                 │
                 ▼
┌─────────────────────────────────────────┐
│  SQL Real-Time Feature Engineering      │
│  • 1-Hour RANGE Velocity Windows        │
│  • 30-Day Rolling Spend Ratios          │
│  • Device, Beneficiary & Auth Telemetry │
└────────────────┬────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────┐
│  3-Layer Hybrid AI Scoring Engine       │
│  • Layer 1: Isolation Forest (Anomaly)  │
│  • Layer 2: NLP Audit Log Risk Scoring  │
│  • Layer 3: Gradient Boosting Ensemble  │
└────────────────┬────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────┐
│  Decision Routing & XAI Copilot         │
│  • Auto-Approve (94.8% STP)             │
│  • Step-Up MFA + L2 Copilot Review      │
│  • Auto-Block + Freeze Beneficiary      │
└────────────────┬────────────────────────┘
                 │
                 ▼
      [Tableau Risk Ops Workbench]
```

---

## Repository Structure

| File | Description |
| :--- | :--- |
| `hybrid_ai_fraud_engine.py` | End-to-end 3-layer ML/NLP pipeline, risk probability calibration, decision routing, and XAI reason-code generator. |
| `payment_gateway_telemetry_raw.csv` | 4,000-row payment gateway telemetry dataset featuring SQL-engineered velocity/spend ratios, geo-jump metrics, and audit log notes. |
| `ai_fraud_risk_bi_output.csv` | Scored output table with anomaly indices, NLP risk scores, final risk probabilities, routing actions, and XAI summaries for Tableau. |
| `Hybrid_AI_Fraud_Risk_Project_Report.pdf` | Executive project report detailing KPIs, corridor risk exposure, SQL queries, architecture, and Tableau dashboard modules. |

---

## SQL Feature Engineering Blueprint

Behavioral velocity and rolling 30-day spend anomalies are computed using time-bounded `RANGE` window functions prior to model inference:

```sql
WITH velocity_features AS (
    SELECT 
        t.transaction_id, t.merchant_id, t.channel, t.corridor, t.txn_amount_inr,
        COUNT(*) OVER (
            PARTITION BY t.merchant_id 
            ORDER BY t.event_timestamp 
            RANGE BETWEEN INTERVAL '1 hour' PRECEDING AND CURRENT ROW
        ) AS txn_velocity_1h,
        ROUND(t.txn_amount_inr / NULLIF(AVG(t.txn_amount_inr) OVER (
            PARTITION BY t.merchant_id 
            ORDER BY t.event_timestamp 
            RANGE BETWEEN INTERVAL '30 days' PRECEDING AND INTERVAL '1 second' PRECEDING
        ), 0), 2) AS amount_vs_30d_avg_ratio
    FROM stream_payment_events t
),
security_context AS (
    SELECT 
        v.*,
        DATEDIFF('day', d.first_seen_at, CURRENT_TIMESTAMP) AS device_age_days,
        DATEDIFF('day', b.verified_at, CURRENT_TIMESTAMP) AS beneficiary_age_days,
        COALESCE(f.failed_attempts_24h, 0) AS failed_auth_24h
    FROM velocity_features v
    LEFT JOIN dim_device_fingerprints d ON v.transaction_id = d.txn_id
    LEFT JOIN dim_beneficiaries b ON v.transaction_id = b.txn_id
    LEFT JOIN fact_auth_failures f ON v.merchant_id = f.merchant_id
)
SELECT * FROM security_context;
```

---

## Quickstart

1. **Install dependencies:**
   ```bash
   pip install pandas numpy scikit-learn
   ```
2. **Run the scoring & XAI copilot engine:**
   ```bash
   python hybrid_ai_fraud_engine.py
   ```
3. **Explore BI outputs:**  
   Load `ai_fraud_risk_bi_output.csv` into **Tableau** to visualize corridor fraud exposure, threshold precision-recall trade-offs, and the L2 Analyst XAI Alert Queue.
