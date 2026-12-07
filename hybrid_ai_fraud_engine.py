import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support

# 1. Load Payment Gateway & Behavioral Telemetry
df = pd.read_csv("payment_gateway_telemetry_raw.csv")

num_cols = [
    "txn_amount_inr", "txn_velocity_1h", "amount_vs_30d_avg_ratio",
    "ip_geo_distance_km", "device_age_days", "failed_auth_24h",
    "beneficiary_age_days", "night_hour_flag"
]
cat_cols = ["merchant_tier", "channel", "corridor"]

# 2. Layer 1 AI: Unsupervised Isolation Forest for Zero-Day Anomaly Scoring
iso_forest = IsolationForest(n_estimators=150, contamination=0.07, random_state=2026)
raw_anomaly = -iso_forest.fit(df[num_cols]).score_samples(df[num_cols])
df["unsupervised_anomaly_idx"] = np.round(
    (raw_anomaly - raw_anomaly.min()) / (raw_anomaly.max() - raw_anomaly.min()), 4
)

# 3. Layer 2 AI: NLP Semantic Risk Extraction on Unstructured Audit Logs
risk_tokens = ["urgent", "override", "bypass", "unrecognized", "unverified", "split", "reset", "immediate"]
df["nlp_memo_risk_score"] = df["audit_log_note"].apply(
    lambda s: np.round(min(1.0, sum(1 for t in risk_tokens if t in s.lower()) * 0.35), 2)
)

# 4. Layer 3 AI: Supervised Gradient Boosting Hybrid Classifier
features = num_cols + ["unsupervised_anomaly_idx", "nlp_memo_risk_score"]
X = pd.get_dummies(df[features + cat_cols], drop_first=True)
y = df["confirmed_fraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=2026, stratify=y
)

clf = GradientBoostingClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.06,
    random_state=2026
)
clf.fit(X_train, y_train)

test_probs = clf.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, test_probs)
prec, rec, f1, _ = precision_recall_fscore_support(y_test, (test_probs >= 0.45).astype(int), average="binary")

print(f"Hybrid AI ROC-AUC: {auc:.4f} | Precision: {prec:.2%} | Recall: {rec:.2%} | F1: {f1:.2%}")

# 5. Real-Time Decision Routing & Explainable AI (XAI) Copilot Summaries
df["ai_fraud_risk_score"] = np.round(clf.predict_proba(X)[:, 1], 4)

def route_transaction(row):
    if row["ai_fraud_risk_score"] >= 0.75:
        return "Auto-Block + Freeze Beneficiary"
    elif row["ai_fraud_risk_score"] >= 0.40:
        return "Step-Up MFA + L2 Analyst Copilot Review"
    return "Auto-Approve (Straight-Through Processing)"

def build_xai_reason(row):
    flags = []
    if row["txn_velocity_1h"] >= 4:
        flags.append(f"High 1h velocity ({row['txn_velocity_1h']} txns)")
    if row["amount_vs_30d_avg_ratio"] >= 2.5:
        flags.append(f"Amount spike ({row['amount_vs_30d_avg_ratio']}x 30d avg)")
    if row["device_age_days"] < 3:
        flags.append(f"New device ({row['device_age_days']}d old)")
    if row["ip_geo_distance_km"] > 400:
        flags.append(f"Geo-jump ({row['ip_geo_distance_km']:.0f} km)")
    if row["beneficiary_age_days"] < 7:
        flags.append(f"New beneficiary ({row['beneficiary_age_days']}d)")
    if row["nlp_memo_risk_score"] >= 0.35:
        flags.append("High-risk audit log semantics")
    return " | ".join(flags[:3]) if flags else "Normal baseline velocity & verified device fingerprint"

df["decision_action"] = df.apply(route_transaction, axis=1)
df["ai_explainability_summary"] = df.apply(build_xai_reason, axis=1)

df.to_csv("ai_fraud_risk_bi_output.csv", index=False)

# 6. Financial Loss Prevention & False-Positive Savings Summary
blocked = df[df["decision_action"] == "Auto-Block + Freeze Beneficiary"]
fraud_prevented_inr = blocked[blocked["confirmed_fraud"] == 1]["txn_amount_inr"].sum()
stp_rate = (df["decision_action"] == "Auto-Approve (Straight-Through Processing)").mean() * 100

print(f"Direct Fraud Loss Prevented: INR {fraud_prevented_inr/1e7:.2f} Cr")
print(f"Straight-Through Processing (Frictionless UX): {stp_rate:.1f}%")
