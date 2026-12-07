-- ============================================================================
-- Real-Time SQL Feature Engineering & Behavioral Telemetry Pipeline
-- Project: Hybrid AI Fraud Detection & Explainable Risk Copilot Engine
-- ============================================================================
-- Produces the engineered behavioral, velocity, and security context features
-- consumed by hybrid_ai_fraud_engine.py and payment_gateway_telemetry_raw.csv.
-- ============================================================================

WITH velocity_features AS (
    SELECT
        t.transaction_id,
        t.merchant_id,
        t.merchant_tier,
        t.channel,
        t.corridor,
        t.txn_amount_inr,
        COUNT(*) OVER (
            PARTITION BY t.merchant_id
            ORDER BY t.event_timestamp
            RANGE BETWEEN INTERVAL '1 hour' PRECEDING AND CURRENT ROW
        ) AS txn_velocity_1h,
        ROUND(
            t.txn_amount_inr / NULLIF(
                AVG(t.txn_amount_inr) OVER (
                    PARTITION BY t.merchant_id
                    ORDER BY t.event_timestamp
                    RANGE BETWEEN INTERVAL '30 days' PRECEDING AND INTERVAL '1 second' PRECEDING
                ),
                0
            ),
            2
        ) AS amount_vs_30d_avg_ratio,
        t.ip_geo_distance_km,
        CASE
            WHEN EXTRACT(HOUR FROM t.event_timestamp) BETWEEN 0 AND 5 THEN 1
            ELSE 0
        END AS night_hour_flag,
        t.audit_log_note,
        t.confirmed_fraud
    FROM stream_payment_events t
),
security_context AS (
    SELECT
        v.transaction_id,
        v.merchant_id,
        v.merchant_tier,
        v.channel,
        v.corridor,
        v.txn_amount_inr,
        v.txn_velocity_1h,
        COALESCE(v.amount_vs_30d_avg_ratio, 1.00) AS amount_vs_30d_avg_ratio,
        v.ip_geo_distance_km,
        DATEDIFF('day', d.first_seen_at, CURRENT_TIMESTAMP) AS device_age_days,
        COALESCE(f.failed_attempts_24h, 0) AS failed_auth_24h,
        DATEDIFF('day', b.verified_at, CURRENT_TIMESTAMP) AS beneficiary_age_days,
        v.night_hour_flag,
        v.audit_log_note,
        v.confirmed_fraud
    FROM velocity_features v
    LEFT JOIN dim_device_fingerprints d ON v.transaction_id = d.txn_id
    LEFT JOIN dim_beneficiaries b ON v.transaction_id = b.txn_id
    LEFT JOIN fact_auth_failures f ON v.merchant_id = f.merchant_id
)
SELECT
    transaction_id,
    merchant_id,
    merchant_tier,
    channel,
    corridor,
    txn_amount_inr,
    txn_velocity_1h,
    amount_vs_30d_avg_ratio,
    ip_geo_distance_km,
    device_age_days,
    failed_auth_24h,
    beneficiary_age_days,
    night_hour_flag,
    audit_log_note,
    confirmed_fraud
FROM security_context;

-- ============================================================================
-- Post-Scoring BI Validation & Corridor Exposure Summary
-- (Executed against ai_fraud_risk_bi_output after hybrid_ai_fraud_engine.py)
-- ============================================================================
SELECT
    corridor,
    COUNT(*) AS total_txns,
    ROUND(SUM(txn_amount_inr) / 10000000.0, 2) AS total_volume_cr,
    SUM(CASE WHEN decision_action = 'Auto-Block + Freeze Beneficiary' AND confirmed_fraud = 1 THEN 1 ELSE 0 END) AS blocked_fraud_txns,
    ROUND(SUM(CASE WHEN decision_action = 'Auto-Block + Freeze Beneficiary' AND confirmed_fraud = 1 THEN txn_amount_inr ELSE 0 END) / 10000000.0, 2) AS fraud_prevented_cr,
    ROUND(100.0 * AVG(CASE WHEN decision_action = 'Auto-Approve (Straight-Through Processing)' THEN 1.0 ELSE 0.0 END), 1) AS stp_auto_approve_pct
FROM ai_fraud_risk_bi_output
GROUP BY corridor
ORDER BY fraud_prevented_cr DESC;
