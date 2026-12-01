import numpy as np  # Import NumPy for numerical arrays and rounding
import pandas as pd  # Import pandas for time-series DataFrames, shift(), and rolling()
import matplotlib.pyplot as plt  # Import Matplotlib for generating the 3-panel capstone diagnostic plot
import xgboost as xgb  # Import XGBoost classifier (Week 3 Day 1)
from sklearn.ensemble import IsolationForest  # Import Isolation Forest for unsupervised anomaly detection (Week 3 Day 2)
from sklearn.metrics import roc_auc_score, f1_score, classification_report  # Import evaluation metrics
import shap  # Import SHAP for exact per-feature root-cause explainability (Week 3 Day 5)
import joblib  # Import joblib for saving the production bundle (Week 3 Day 5 & 6)

pd.set_option("display.max_columns", None)  # Print all columns cleanly in console
pd.set_option("display.width", 1000)  # Prevent line wrapping in wide tables

# ==========================================================
# STEP 1: MANUAL 36-HOUR MULTI-FAULT PUMP TELEMETRY DATASET
# ==========================================================
# Fault 1 (Hours 8-9, Train): Overheating Fault (High Temp, Normal Pressure)
# Fault 2 (Hours 17-18, Train): Cavitation Fault (Normal Temp, High Vib, Low Pressure)
# Fault 3 (Hours 29-30, Future Test): Unseen Cavitation Fault in Future Window!
hours = pd.date_range(start="2026-01-01 00:00", periods=36, freq="1h")  # Create 36 hourly timestamps

temp_c = [
    68.0, 69.0, 68.5, 70.0, 69.2, 68.8, 70.1, 69.5,  # Hours 0-7 (Healthy)
    96.0, 102.5,                                     # Hours 8-9 (Fault 1: Overheating)
    70.0, 69.0, 68.5, 69.5, 70.2, 69.8, 69.0,        # Hours 10-16 (Healthy)
    71.5, 72.0,                                      # Hours 17-18 (Fault 2: Cavitation - Temp stays normal!)
    70.5, 69.5, 69.0, 68.8, 69.4,                    # Hours 19-23 (Healthy - End of Train)
    69.0, 69.5, 68.8, 69.2, 70.0,                    # Hours 24-28 (Healthy - Start of Future Test)
    72.5, 73.0,                                      # Hours 29-30 (Fault 3: Cavitation in Future Test!)
    70.2, 69.4, 68.9, 69.1, 68.7                     # Hours 31-35 (Healthy after repair)
]

vibration = [
    2.1, 2.2, 2.0, 2.3, 2.1, 2.2, 2.3, 2.1,  # Hours 0-7 (Healthy)
    4.6, 5.1,                                # Hours 8-9 (Fault 1: Moderate vibration)
    2.2, 2.1, 2.3, 2.2, 2.4, 2.3, 2.2,       # Hours 10-16 (Healthy)
    6.8, 7.3,                                # Hours 17-18 (Fault 2: Severe vibration spike!)
    2.1, 2.2, 2.3, 2.2, 2.4,                 # Hours 19-23 (Healthy)
    2.2, 2.3, 2.1, 2.2, 2.3,                 # Hours 24-28 (Healthy)
    7.0, 7.5,                                # Hours 29-30 (Fault 3: Severe vibration spike!)
    2.3, 2.2, 2.1, 2.2, 2.1                  # Hours 31-35 (Healthy)
]

pressure = [
    12.0, 12.1, 11.9, 12.2, 12.0, 12.1, 11.9, 12.0,  # Hours 0-7 (Healthy)
    11.6, 11.4,                                      # Hours 8-9 (Fault 1: Pressure stays normal)
    12.1, 12.0, 11.9, 12.2, 12.0, 12.1, 12.0,        # Hours 10-16 (Healthy)
    7.4,  7.0,                                       # Hours 17-18 (Fault 2: Sharp pressure drop!)
    12.0, 12.1, 11.9, 12.0, 12.2,                    # Hours 19-23 (Healthy)
    12.1, 12.0, 11.9, 12.1, 12.0,                    # Hours 24-28 (Healthy)
    7.2,  6.9,                                       # Hours 29-30 (Fault 3: Sharp pressure drop!)
    12.0, 12.1, 11.9, 12.0, 12.1                     # Hours 31-35 (Healthy)
]

failure = [0]*8 + [1, 1] + [0]*7 + [1, 1] + [0]*10 + [1, 1] + [0]*5  # Ground-truth fault labels

df = pd.DataFrame({"Temp_C": temp_c, "Vibration": vibration, "Pressure": pressure, "Failure": failure}, index=hours)

# ==========================================================
# STEP 2: TIME-SERIES FEATURE ENGINEERING (DAY 3)
# ==========================================================
df["Vib_Diff_1h"] = df["Vibration"] - df["Vibration"].shift(1)  # 1-hour vibration jump
df["Temp_Diff_1h"] = df["Temp_C"] - df["Temp_C"].shift(1)  # 1-hour temperature jump
df["Press_Diff_1h"] = df["Pressure"] - df["Pressure"].shift(1)  # 1-hour pressure change

# Shifted 4-hour rolling baseline (strictly past 4 hours -> zero data leakage!)
df["Vib_Roll_Mean_4h"] = df["Vibration"].shift(1).rolling(window=4).mean()  # Trailing 4h mean
df["Vib_Roll_Std_4h"] = df["Vibration"].shift(1).rolling(window=4).std()  # Trailing 4h std dev
df["Vib_Roll_Z"] = (df["Vibration"] - df["Vib_Roll_Mean_4h"]) / (df["Vib_Roll_Std_4h"] + 1e-6)  # Dynamic Z-score

df_clean = df.dropna().copy()  # Drop first 4 warm-up rows

# Strict Chronological Split: First 20 clean rows = Train, Last 12 = Future Test
train_df = df_clean.iloc[:20].copy()  # Past window (contains Overheating + Cavitation examples)
test_df = df_clean.iloc[20:].copy()  # Unseen future window (contains Future Cavitation Fault 3)

features = ["Temp_C", "Vibration", "Pressure", "Vib_Diff_1h", "Temp_Diff_1h", "Press_Diff_1h", "Vib_Roll_Z"]

# ==========================================================
# STEP 3: DUAL-LAYER MODELING (ISOLATION FOREST + XGBOOST)
# ==========================================================
# Layer 1: Unsupervised Isolation Forest (detects anomalies without labels)
iso_forest = IsolationForest(contamination=0.20, random_state=42)  # Expect ~20% fault hours
iso_forest.fit(train_df[features])  # Fit strictly on past training window
test_df["Iso_Flag"] = np.where(iso_forest.predict(test_df[features]) == -1, 1, 0)  # Convert -1 anomaly to 1

# Layer 2: Supervised XGBoost Classifier (learns distinct multi-sensor fault signatures)
xgb_model = xgb.XGBClassifier(
    n_estimators=50,
    max_depth=2,
    learning_rate=0.15,
    colsample_bytree=0.75,  # Prevent single-sensor shortcut
    random_state=42
)
xgb_model.fit(train_df[features], train_df["Failure"])  # Train strictly on past window

test_df["XGB_Prob"] = np.round(xgb_model.predict_proba(test_df[features])[:, 1], 4)  # Fault probability
test_df["XGB_Pred"] = xgb_model.predict(test_df[features])  # Binary prediction

print("=== STEP 1: FUTURE TEST WINDOW DUAL-LAYER PREDICTIONS (12 HOURS) ===")
view_cols = ["Temp_C", "Vibration", "Pressure", "Vib_Roll_Z", "Failure", "Iso_Flag", "XGB_Prob", "XGB_Pred"]
print(test_df[view_cols].round(3))
print(f"\nFuture Test ROC-AUC : {roc_auc_score(test_df['Failure'], test_df['XGB_Prob']):.4f}")
print(f"Future Test F1-Score: {f1_score(test_df['Failure'], test_df['XGB_Pred']):.4f}\n")

# ==========================================================
# STEP 4: SHAP ROOT-CAUSE DIAGNOSIS ON FUTURE FAULT (2026-01-02 05:00)
# ==========================================================
fault_row = test_df.loc[["2026-01-02 05:00:00"], features]  # Extract first hour of Future Fault 3
explainer = shap.TreeExplainer(xgb_model)  # Initialize exact SHAP TreeExplainer
shap_vals = explainer.shap_values(fault_row)[0]  # Compute SHAP log-odds contributions

shap_report = pd.DataFrame({
    "Feature": features,
    "Live_Value": np.round(fault_row.iloc[0].values, 3),
    "SHAP_Impact": np.round(shap_vals, 4)
}).sort_values("SHAP_Impact", ascending=False)

print("=== STEP 2: SHAP ROOT-CAUSE REPORT FOR FUTURE FAULT (2026-01-02 05:00) ===")
print(shap_report.to_string(index=False))

# ==========================================================
# STEP 5: SAVE COMPLETE PRODUCTION BUNDLE VIA JOBLIB (DAY 5 & 6)
# ==========================================================
production_bundle = {
    "xgb_model": xgb_model,
    "iso_forest": iso_forest,
    "features": features,
    "version": "v1.0_week3_capstone"
}
joblib.dump(production_bundle, "week3_capstone_bundle.joblib")  # Save complete bundle for deployment
print("\n=== STEP 3: SAVED PRODUCTION BUNDLE TO 'week3_capstone_bundle.joblib' ===")

# ==========================================================
# STEP 6: 3-PANEL CAPSTONE DIAGNOSTIC VISUALIZATION
# ==========================================================
fig, axes = plt.subplots(3, 1, figsize=(12, 8.2))  # Create 3 stacked panels

# Panel 1: Rolling Z-Score across all 32 clean hours
axes[0].plot(df_clean.index, df_clean["Vib_Roll_Z"], marker="o", color="#d97706", label="Dynamic Rolling Z-Score")
axes[0].axhline(3.0, color="#dc2626", linestyle="--", label="Alert Threshold (Z = +3.0σ)")
axes[0].axvline(test_df.index[0], color="#111827", linestyle=":", linewidth=1.8, label="Train / Future Test Split")
axes[0].set_title("Layer 1: Dynamic Rolling Z-Score Across 32-Hour Telemetry", fontsize=10.5, fontweight="bold")
axes[0].set_ylabel("Z-Score (σ)")
axes[0].legend(loc="upper left", fontsize=8.5)
axes[0].grid(True, linestyle="--", alpha=0.4)

# Panel 2: Future Test Set — XGBoost Fault Probability vs Isolation Forest Flags
axes[1].plot(test_df.index, test_df["XGB_Prob"], marker="s", color="#1f77b4", linewidth=2, label="XGBoost Fault Probability")
iso_hits = test_df[test_df["Iso_Flag"] == 1]  # Filter hours flagged by Isolation Forest
axes[1].scatter(iso_hits.index, iso_hits["XGB_Prob"], color="#dc2626", s=110, zorder=5, label="Isolation Forest Anomaly (-1)")
axes[1].axhline(0.5, color="#6b7280", linestyle="--", label="Decision Threshold (0.50)")
axes[1].set_title("Layer 2: Future Test Window — Dual-Model Consensus (ROC-AUC = 1.00)", fontsize=10.5, fontweight="bold")
axes[1].set_ylabel("Fault Probability")
axes[1].set_ylim(-0.05, 1.1)
axes[1].legend(loc="upper left", fontsize=8.5)
axes[1].grid(True, linestyle="--", alpha=0.4)

# Panel 3: SHAP Root-Cause Horizontal Bar Chart for Future Fault 3
colors = ["#dc2626" if v > 0 else "#2563eb" for v in shap_report["SHAP_Impact"]]
axes[2].barh(shap_report["Feature"][::-1], shap_report["SHAP_Impact"][::-1], color=colors[::-1], height=0.55)
axes[2].axvline(0, color="#111827", linewidth=1.0)
axes[2].set_title("Layer 3: SHAP Root-Cause Breakdown at 2026-01-02 05:00 (Cavitation Fault)", fontsize=10.5, fontweight="bold")
axes[2].set_xlabel("SHAP Impact (Log-Odds Contribution)")
axes[2].grid(axis="x", linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig("week3_day7_capstone.png", dpi=150)
plt.show()