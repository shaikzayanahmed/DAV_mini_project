"""Build the complete Google Colab notebook for DAV Mini Project (Exp 1-12)."""
import json
from pathlib import Path


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip().splitlines()],
    }


def main() -> None:
    cells = [
        md_cell(
            """# EV Battery Health, Driving Range & Warranty Risk Analytics Over Time
**Course:** Data Analytics and Visualization (`1BEC306`) — Mini Project  
**Domain:** Automotive / Sustainability & Fleet Financial Analytics  

### Problem Statement
Electric vehicle (EV) adoption and fleet economics depend heavily on battery longevity (**State of Health, `SoH %`**) and predictable real-world **Driving Range (`km`)**. Over time, batteries degrade due to vehicle age (`Months_Elapsed`), cumulative `Charge_Cycles`, frequent DC fast charging (`Fast_Charge_Pct`), extreme ambient temperatures, and battery chemistry (`LFP`, `NMC`, `NCA`).  

This end-to-end analytics pipeline covers all core stages of the project:
1. Telemetry Data Foundations (NumPy & Pandas)
2. Data Wrangling & Exploratory Data Analysis (Merging, Concatenation, GroupBy, Pivot Tables, Descriptive Stats)
3. Visual Analytics & Statistical Hypothesis Testing (Matplotlib & Seaborn)
4. Data Preprocessing (Mean, Median, Forward-Fill Imputation & Categorical Encoding)
5. Outlier Detection & Treatment (IQR & Z-Score)
6. Feature Engineering, Scaling & PCA
7. Driving Range & SoH Prediction via Linear Regression ($R^2$, RMSE, Residual Checks)
8. Warranty Risk Classification via Logistic Regression (`Battery_Degraded`: SoH < 80%)
9. Tree-Based Risk Classification & Feature Importance (Decision Tree)
10. Fleet Usage Segmentation via K-Means Clustering (Elbow Method & Cluster Profiling)
11. Hierarchical Fleet Clustering (Dendrogram & Agglomerative Clustering)
12. Interactive Plotly Visuals, Financial Warranty Impact & 5 Key Findings"""
        ),
        code_cell(
            """# Setup: Works both in Google Colab and Local Jupyter
import os
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import plotly.express as px
import plotly.graph_objects as go

from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)
from scipy.cluster.hierarchy import dendrogram, linkage

sns.set_theme(style="whitegrid", palette="viridis")
plt.rcParams["figure.figsize"] = (9, 5)

# Locate data files (local ./data/ or Google Colab upload)
data_dir = Path("data")
if not (data_dir / "ev_vehicles.csv").exists():
    if Path("../data/ev_vehicles.csv").exists():
        data_dir = Path("../data")
    else:
        try:
            from google.colab import files
            print("Please upload ev_vehicles.csv and ev_battery_logs.csv")
            uploaded = files.upload()
            data_dir = Path(".")
        except ImportError:
            raise FileNotFoundError("Place ev_vehicles.csv and ev_battery_logs.csv inside ./data/")

print(f"Using data directory: {data_dir.resolve()}")"""
        ),
        md_cell(
            """---
## 1. Telemetry Data Foundations (NumPy & Pandas Basics)
Demonstrating NumPy array operations, DataFrame creation, indexing, and slicing on EV telemetry samples."""
        ),
        code_cell(
            """# NumPy array operations on sample EV battery telemetry
sample_soh = np.array([99.5, 96.2, 92.8, 88.4, 83.1, 78.6])
sample_rated_range = np.array([437, 437, 437, 437, 437, 437])
estimated_range = sample_rated_range * (sample_soh / 100.0)

print("Sample SoH (%):", sample_soh)
print("Estimated Range (km):", np.round(estimated_range, 2))
print(f"Mean SoH: {sample_soh.mean():.2f}% | Std Dev: {sample_soh.std():.2f}%")
print("Months below 85% SoH (boolean mask):", sample_soh[sample_soh < 85.0])

# Pandas DataFrame creation, indexing & slicing
demo_df = pd.DataFrame({
    "Month": [0, 12, 24, 36, 48, 60],
    "SoH_Pct": sample_soh,
    "Est_Range_km": np.round(estimated_range, 1),
})
print("\\nDemo DataFrame (loc slicing rows 1:4):")
display(demo_df.loc[1:4, ["Month", "SoH_Pct", "Est_Range_km"]])
print("First 2 rows via iloc:")
display(demo_df.iloc[:2])"""
        ),
        md_cell(
            """---
## 2. Data Wrangling & Exploratory Data Analysis
Loading `ev_vehicles.csv` and `ev_battery_logs.csv`, checking missing values & duplicates, merging datasets, demonstrating concatenation, and computing descriptive statistics, GroupBy summaries, and Pivot Tables."""
        ),
        code_cell(
            """vehicles_df = pd.read_csv(data_dir / "ev_vehicles.csv")
logs_df = pd.read_csv(data_dir / "ev_battery_logs.csv")

print("Vehicles shape:", vehicles_df.shape)
print("Battery Logs shape:", logs_df.shape)

print("\\nMissing values in logs_df:")
print(logs_df.isna().sum())

dup_count = logs_df.duplicated().sum()
print(f"\\nExact duplicate rows in logs_df: {dup_count}")
logs_df = logs_df.drop_duplicates().reset_index(drop=True)
print("Shape after dropping duplicates:", logs_df.shape)

# Merging vehicles metadata with time-series battery logs
df = pd.merge(logs_df, vehicles_df, on="Vehicle_ID", how="inner")
print("\\nMerged Master DataFrame shape:", df.shape)
display(df.head())

# Concatenation demonstration (combining LFP and NMC fleet subsets)
lfp_sub = df[df["Battery_Chemistry"] == "LFP"].head(3)
nmc_sub = df[df["Battery_Chemistry"] == "NMC"].head(3)
concat_demo = pd.concat([lfp_sub, nmc_sub], axis=0)
print("\\nConcatenation Demo (3 LFP + 3 NMC rows):", concat_demo.shape)"""
        ),
        code_cell(
            """# Descriptive statistics (Pandas + SciPy skewness & kurtosis)
num_cols = [
    "Months_Elapsed", "Charge_Cycles", "Avg_Ambient_Temp_C",
    "Fast_Charge_Pct", "Depth_of_Discharge_Pct",
    "Internal_Resistance_mOhm", "SoH_Pct", "Actual_Range_km"
]
desc = df[num_cols].describe().T
desc["median"] = df[num_cols].median()
desc["variance"] = df[num_cols].var()
desc["skewness"] = df[num_cols].skew()
desc["kurtosis"] = df[num_cols].kurt()
display(desc[["count", "mean", "median", "std", "variance", "skewness", "kurtosis", "min", "max"]].round(2))

# GroupBy analysis by Battery Chemistry
print("\\nGroupBy Battery Chemistry (Mean SoH, Range, Cycles):")
display(
    df.groupby("Battery_Chemistry")[["SoH_Pct", "Actual_Range_km", "Charge_Cycles", "Battery_Degraded"]]
    .mean()
    .round(2)
)

# Pivot Table: Average SoH % by Chemistry and Primary Charger
pivot_soh = pd.pivot_table(
    df,
    values="SoH_Pct",
    index="Battery_Chemistry",
    columns="Primary_Charger",
    aggfunc="mean",
).round(2)
print("\\nPivot Table — Mean SoH (%) by Chemistry vs Primary Charger:")
display(pivot_soh)"""
        ),
        md_cell(
            """---
## 3. Visual Analytics & Statistical Hypothesis Testing
Creating histograms, box plots, scatter plots, time-series degradation trends, pair plots, and correlation heatmaps."""
        ),
        code_cell(
            """# 1. Histograms of SoH % and Actual Range (km)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.histplot(df["SoH_Pct"].dropna(), kde=True, ax=axes[0], color="teal")
axes[0].axvline(80, color="red", linestyle="--", label="Warranty Threshold (80%)")
axes[0].set_title("Distribution of Battery State of Health (SoH %)")
axes[0].legend()

sns.histplot(df["Actual_Range_km"].dropna(), kde=True, ax=axes[1], color="royalblue")
axes[1].set_title("Distribution of Actual Driving Range (km)")
plt.tight_layout()
plt.show()

# 2. Box plots: Actual Range by Battery Chemistry & SoH by Climate Zone
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.boxplot(data=df, x="Battery_Chemistry", y="Actual_Range_km", ax=axes[0])
axes[0].set_title("Actual Range (km) by Battery Chemistry")

sns.boxplot(data=df, x="Climate_Zone", y="SoH_Pct", ax=axes[1])
axes[1].set_title("Battery SoH (%) by Climate Zone")
plt.tight_layout()
plt.show()"""
        ),
        code_cell(
            """# 3. Scatter & Time-Series Degradation Trend (SoH % & Range vs Months Elapsed)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.lineplot(data=df, x="Months_Elapsed", y="SoH_Pct", hue="Battery_Chemistry", marker="o", ax=axes[0])
axes[0].axhline(80, color="red", linestyle="--", label="80% Warranty Cutoff")
axes[0].set_title("Battery SoH (%) Degradation Over Time by Chemistry")
axes[0].set_ylabel("State of Health (%)")

sns.scatterplot(
    data=df.sample(min(500, len(df)), random_state=42),
    x="Charge_Cycles", y="Actual_Range_km", hue="Battery_Chemistry", alpha=0.7, ax=axes[1]
)
axes[1].set_title("Actual Driving Range (km) vs Charge Cycles")
plt.tight_layout()
plt.show()

# 4. Pair plot on key features
pair_cols = ["Months_Elapsed", "Charge_Cycles", "Fast_Charge_Pct", "SoH_Pct", "Actual_Range_km", "Battery_Chemistry"]
sns.pairplot(df[pair_cols].dropna().sample(400, random_state=42), hue="Battery_Chemistry", corner=True)
plt.suptitle("Pair Plot of EV Battery Degradation Features", y=1.02)
plt.show()

# 5. Correlation Heatmap
plt.figure(figsize=(10, 7))
corr_matrix = df[num_cols + ["Nominal_Capacity_kWh", "Rated_Range_km", "Battery_Degraded"]].corr()
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
plt.title("Correlation Heatmap of EV Battery & Range Features")
plt.tight_layout()
plt.show()

# Hypothesis Testing (t-test: LFP vs NCA SoH, Chi-Square: Charger Type vs Degradation)
lfp_soh = df[df["Battery_Chemistry"] == "LFP"]["SoH_Pct"].dropna()
nca_soh = df[df["Battery_Chemistry"] == "NCA"]["SoH_Pct"].dropna()
t_stat, p_val_t = stats.ttest_ind(lfp_soh, nca_soh, equal_var=False)
print(f"Welch's t-test (LFP vs NCA SoH): t = {t_stat:.3f}, p = {p_val_t:.4e}")

contingency = pd.crosstab(df["Primary_Charger"], df["Battery_Degraded"])
chi2, p_val_chi, _, _ = stats.chi2_contingency(contingency)
print(f"Chi-Square Test (Primary_Charger vs Battery_Degraded): chi2 = {chi2:.3f}, p = {p_val_chi:.4e}")"""
        ),
        md_cell(
            """---
## 4. Data Preprocessing (Imputation & Categorical Encoding)
Handling missing values using **Forward Fill (`ffill`)** for time-series `SoH_Pct` per vehicle, **Mean** imputation for `Avg_Ambient_Temp_C`, and **Median** imputation for skewed sensor columns (`Fast_Charge_Pct`, `Internal_Resistance_mOhm`), followed by categorical encoding."""
        ),
        code_cell(
            """df_clean = df.sort_values(["Vehicle_ID", "Months_Elapsed"]).reset_index(drop=True).copy()

print("Missing values BEFORE imputation:")
print(df_clean[["SoH_Pct", "Avg_Ambient_Temp_C", "Fast_Charge_Pct", "Internal_Resistance_mOhm"]].isna().sum())

# 1. Forward Fill (ffill) per Vehicle_ID for time-series SoH_Pct
df_clean["SoH_Pct"] = df_clean.groupby("Vehicle_ID")["SoH_Pct"].ffill()

# 2. Mean Imputation for Ambient Temperature
df_clean["Avg_Ambient_Temp_C"] = df_clean["Avg_Ambient_Temp_C"].fillna(df_clean["Avg_Ambient_Temp_C"].mean())

# 3. Median Imputation for Fast_Charge_Pct & Internal_Resistance_mOhm
for col in ["Fast_Charge_Pct", "Internal_Resistance_mOhm"]:
    df_clean[col] = df_clean[col].fillna(df_clean[col].median())

print("\\nMissing values AFTER imputation:")
print(df_clean[["SoH_Pct", "Avg_Ambient_Temp_C", "Fast_Charge_Pct", "Internal_Resistance_mOhm"]].isna().sum())

# Categorical Encoding: LabelEncoder + One-Hot Encoding
le_chem = LabelEncoder()
df_clean["Chemistry_Code"] = le_chem.fit_transform(df_clean["Battery_Chemistry"])

df_encoded = pd.get_dummies(
    df_clean,
    columns=["Battery_Chemistry", "Climate_Zone", "Primary_Charger"],
    drop_first=False,
    dtype=int,
)
print("\\nEncoded columns added. New shape:", df_encoded.shape)"""
        ),
        md_cell(
            """---
## 5. Outlier Detection and Treatment (IQR & Z-Score)
Detecting anomalous sensor spikes in `Actual_Range_km` and `Avg_Ambient_Temp_C` using **IQR** and **Z-score** methods, then applying IQR capping (Winsorization)."""
        ),
        code_cell(
            """def detect_iqr_outliers(series: pd.Series):
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = (series < lower) | (series > upper)
    return mask, lower, upper

for col in ["Actual_Range_km", "Avg_Ambient_Temp_C"]:
    iqr_mask, low, high = detect_iqr_outliers(df_clean[col])
    z_scores = np.abs(stats.zscore(df_clean[col]))
    z_mask = z_scores > 3.0
    print(f"{col}: IQR outliers = {iqr_mask.sum()} (bounds: [{low:.2f}, {high:.2f}]), Z-score (|Z|>3) outliers = {z_mask.sum()}")

# Visualize before & after treatment for Actual_Range_km and Avg_Ambient_Temp_C
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
sns.boxplot(x=df_clean["Actual_Range_km"], ax=axes[0, 0], color="salmon")
axes[0, 0].set_title("Actual_Range_km — Before Outlier Treatment")

sns.boxplot(x=df_clean["Avg_Ambient_Temp_C"], ax=axes[0, 1], color="salmon")
axes[0, 1].set_title("Avg_Ambient_Temp_C — Before Outlier Treatment")

# Apply IQR Capping
for col in ["Actual_Range_km", "Avg_Ambient_Temp_C"]:
    _, low, high = detect_iqr_outliers(df_clean[col])
    df_clean[col] = df_clean[col].clip(lower=low, upper=high)
    df_encoded[col] = df_clean[col]

sns.boxplot(x=df_clean["Actual_Range_km"], ax=axes[1, 0], color="mediumseagreen")
axes[1, 0].set_title("Actual_Range_km — After IQR Capping")

sns.boxplot(x=df_clean["Avg_Ambient_Temp_C"], ax=axes[1, 1], color="mediumseagreen")
axes[1, 1].set_title("Avg_Ambient_Temp_C — After IQR Capping")

plt.tight_layout()
plt.show()"""
        ),
        md_cell(
            """---
## 6. Feature Engineering, Scaling & PCA
Engineering domain features (`Range_Retention_Pct`, `Cycles_Per_Month`), applying **Normalization (`MinMaxScaler`)** and **Standardization (`StandardScaler`)**, and running **Principal Component Analysis (PCA)**."""
        ),
        code_cell(
            """# Feature engineering
df_clean["Range_Retention_Pct"] = (df_clean["Actual_Range_km"] / df_clean["Rated_Range_km"]) * 100.0
df_clean["Cycles_Per_Month"] = df_clean["Charge_Cycles"] / (df_clean["Months_Elapsed"] + 1.0)
df_encoded["Range_Retention_Pct"] = df_clean["Range_Retention_Pct"]
df_encoded["Cycles_Per_Month"] = df_clean["Cycles_Per_Month"]

pca_features = [
    "Months_Elapsed", "Charge_Cycles", "Avg_Ambient_Temp_C",
    "Fast_Charge_Pct", "Depth_of_Discharge_Pct",
    "Internal_Resistance_mOhm", "Nominal_Capacity_kWh"
]

# Normalization & Standardization
minmax_scaler = MinMaxScaler()
X_norm = minmax_scaler.fit_transform(df_clean[pca_features])

std_scaler = StandardScaler()
X_std = std_scaler.fit_transform(df_clean[pca_features])

print("Normalized feature range (min, max):", X_norm.min().round(2), X_norm.max().round(2))
print("Standardized feature mean & std:", X_std.mean().round(4), X_std.std().round(2))

# PCA for Dimensionality Reduction
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_std)
print("Explained Variance Ratio (PC1, PC2):", np.round(pca.explained_variance_ratio_, 4))
print(f"Total Variance Retained by 2 PCs: {pca.explained_variance_ratio_.sum() * 100:.2f}%")

plt.figure(figsize=(8, 5))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=df_clean["Battery_Degraded"], cmap="coolwarm", alpha=0.65)
plt.colorbar(scatter, label="Battery_Degraded (1 = SoH < 80%)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("2D PCA Projection of EV Battery Telemetry")
plt.tight_layout()
plt.show()"""
        ),
        md_cell(
            """---
## 7. Driving Range & SoH Prediction (Simple & Multiple Linear Regression)
- **Simple Linear Regression:** Predicting `SoH_Pct` from `Months_Elapsed`.
- **Multiple Linear Regression:** Predicting `Actual_Range_km` using time, cycles, temperature, fast-charge %, rated range, and encoded categories, evaluated via $R^2$, RMSE, and residual diagnostics."""
        ),
        code_cell(
            """# 7A. Simple Linear Regression: Months_Elapsed -> SoH_Pct
X_simple = df_clean[["Months_Elapsed"]]
y_soh = df_clean["SoH_Pct"]
Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(X_simple, y_soh, test_size=0.2, random_state=42)

slr = LinearRegression().fit(Xs_tr, ys_tr)
ys_pred = slr.predict(Xs_te)
print(f"Simple LR (Months -> SoH %): Slope = {slr.coef_[0]:.4f}/month, Intercept = {slr.intercept_:.2f}%")
print(f"Simple LR Test R2 = {r2_score(ys_te, ys_pred):.4f}, RMSE = {np.sqrt(mean_squared_error(ys_te, ys_pred)):.2f}%")

plt.figure(figsize=(8, 4.5))
plt.scatter(Xs_te, ys_te, alpha=0.5, label="Actual SoH %")
plt.plot(np.sort(Xs_te.values.ravel()), slr.predict(np.sort(Xs_te.values, axis=0)), color="red", linewidth=2, label="Regression Line")
plt.xlabel("Months Elapsed")
plt.ylabel("SoH (%)")
plt.title("Simple Linear Regression: Battery SoH (%) vs Time (Months)")
plt.legend()
plt.tight_layout()
plt.show()

# 7B. Multiple Linear Regression: Predicting Actual_Range_km
mlr_cols = [
    "Months_Elapsed", "Charge_Cycles", "Avg_Ambient_Temp_C",
    "Fast_Charge_Pct", "Depth_of_Discharge_Pct", "SoH_Pct", "Rated_Range_km",
    "Battery_Chemistry_LFP", "Battery_Chemistry_NCA", "Battery_Chemistry_NMC",
    "Climate_Zone_Cold", "Climate_Zone_Hot", "Climate_Zone_Temperate"
]
X_mlr = df_encoded[mlr_cols]
y_range = df_encoded["Actual_Range_km"]
Xm_tr, Xm_te, ym_tr, ym_te = train_test_split(X_mlr, y_range, test_size=0.2, random_state=42)

mlr = LinearRegression().fit(Xm_tr, ym_tr)
ym_pred = mlr.predict(Xm_te)
print(f"\\nMultiple LR (Actual Range km): Test R2 = {r2_score(ym_te, ym_pred):.4f}, RMSE = {np.sqrt(mean_squared_error(ym_te, ym_pred)):.2f} km")

# Residual assumption checks
residuals = ym_te - ym_pred
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].scatter(ym_pred, residuals, alpha=0.6)
axes[0].axhline(0, color="red", linestyle="--")
axes[0].set_title("Residuals vs Predicted Range (Homoscedasticity Check)")
axes[0].set_xlabel("Predicted Range (km)")
axes[0].set_ylabel("Residuals (km)")

sns.histplot(residuals, kde=True, ax=axes[1], color="purple")
axes[1].set_title("Residual Distribution (Normality Check)")
plt.tight_layout()
plt.show()"""
        ),
        md_cell(
            """---
## 8. Warranty Risk Classification (Logistic Regression)
Predicting **`Battery_Degraded`** (`1` if $\\text{SoH} < 80\\%$, else `0`) using operational and environmental predictors, evaluated with Confusion Matrix, Accuracy, Precision, Recall, F1-Score, and 5-fold Cross-Validation."""
        ),
        code_cell(
            """clf_features = [
    "Months_Elapsed", "Charge_Cycles", "Avg_Ambient_Temp_C",
    "Fast_Charge_Pct", "Depth_of_Discharge_Pct", "Nominal_Capacity_kWh",
    "Battery_Chemistry_LFP", "Battery_Chemistry_NCA", "Battery_Chemistry_NMC",
    "Climate_Zone_Cold", "Climate_Zone_Hot", "Climate_Zone_Temperate"
]
X_clf = df_encoded[clf_features]
y_clf = df_encoded["Battery_Degraded"]

Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf)

scaler_clf = StandardScaler()
Xc_tr_sc = scaler_clf.fit_transform(Xc_tr)
Xc_te_sc = scaler_clf.transform(Xc_te)

log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(Xc_tr_sc, yc_tr)
yc_pred_lr = log_reg.predict(Xc_te_sc)

cv_acc = cross_val_score(log_reg, scaler_clf.fit_transform(X_clf), y_clf, cv=5, scoring="accuracy")
print(f"Logistic Regression 5-Fold CV Accuracy: {cv_acc.mean():.4f} +/- {cv_acc.std():.4f}")
print(f"Test Accuracy: {accuracy_score(yc_te, yc_pred_lr):.4f} | Precision: {precision_score(yc_te, yc_pred_lr):.4f} | Recall: {recall_score(yc_te, yc_pred_lr):.4f} | F1: {f1_score(yc_te, yc_pred_lr):.4f}")
print("\\nClassification Report:\\n", classification_report(yc_te, yc_pred_lr))

plt.figure(figsize=(5, 4))
sns.heatmap(confusion_matrix(yc_te, yc_pred_lr), annot=True, fmt="d", cmap="Blues")
plt.title("Logistic Regression Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()"""
        ),
        md_cell(
            """---
## 9. Tree-Based Risk Classification (Decision Tree)
Building, visualizing, and evaluating a `DecisionTreeClassifier` for `Battery_Degraded` and inspecting top feature importances."""
        ),
        code_cell(
            """dt_clf = DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=42)
dt_clf.fit(Xc_tr, yc_tr)
yc_pred_dt = dt_clf.predict(Xc_te)

print(f"Decision Tree Test Accuracy: {accuracy_score(yc_te, yc_pred_dt):.4f} | Precision: {precision_score(yc_te, yc_pred_dt):.4f} | Recall: {recall_score(yc_te, yc_pred_dt):.4f} | F1: {f1_score(yc_te, yc_pred_dt):.4f}")

# Visualize Decision Tree
plt.figure(figsize=(18, 8))
plot_tree(dt_clf, feature_names=clf_features, class_names=["Healthy", "Degraded"], filled=True, rounded=True, fontsize=9)
plt.title("Decision Tree Classifier for EV Battery Degradation Risk")
plt.show()

# Feature Importance
imp = pd.Series(dt_clf.feature_importances_, index=clf_features).sort_values(ascending=True)
plt.figure(figsize=(8, 4.5))
imp.tail(8).plot(kind="barh", color="darkcyan")
plt.title("Top Decision Tree Feature Importances")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()"""
        ),
        md_cell(
            """---
## 10. Fleet Segmentation (K-Means Clustering)
Aggregating telemetry to the latest snapshot (month 60) per EV, finding optimal $K$ using the **Elbow Method**, and visualizing fleet clusters."""
        ),
        code_cell(
            """# Latest snapshot per vehicle (120 vehicles)
fleet_latest = df_clean.sort_values("Months_Elapsed").groupby("Vehicle_ID").tail(1).reset_index(drop=True)
cluster_cols = ["Charge_Cycles", "Fast_Charge_Pct", "Avg_Ambient_Temp_C", "SoH_Pct", "Range_Retention_Pct"]
X_clust = StandardScaler().fit_transform(fleet_latest[cluster_cols])

# Elbow Method
inertias = []
K_range = range(1, 9)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_clust)
    inertias.append(km.inertia_)

plt.figure(figsize=(7, 4))
plt.plot(K_range, inertias, marker="o")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia (WCSS)")
plt.title("Elbow Method for Optimal K")
plt.tight_layout()
plt.show()

# Fit K-Means with K=3
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
fleet_latest["KMeans_Cluster"] = kmeans.fit_predict(X_clust)

pca_fleet = PCA(n_components=2, random_state=42).fit_transform(X_clust)
plt.figure(figsize=(8, 5))
sns.scatterplot(x=pca_fleet[:, 0], y=pca_fleet[:, 1], hue=fleet_latest["KMeans_Cluster"], palette="Set1", s=80)
plt.title("K-Means Fleet Clusters (PCA 2D Projection)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.tight_layout()
plt.show()

print("K-Means Cluster Profiles (Mean Values):")
display(fleet_latest.groupby("KMeans_Cluster")[cluster_cols + ["Battery_Degraded"]].mean().round(2))"""
        ),
        md_cell(
            """---
## 11. Hierarchical Fleet Clustering (Dendrogram & Agglomerative Clustering)
Building a Ward-linkage dendrogram and applying `AgglomerativeClustering` to compare with K-Means."""
        ),
        code_cell(
            """Z = linkage(X_clust, method="ward")
plt.figure(figsize=(12, 5))
dendrogram(Z, truncate_mode="lastp", p=20, leaf_rotation=45, leaf_font_size=10)
plt.title("Hierarchical Clustering Dendrogram (Ward Linkage, Truncated)")
plt.xlabel("Vehicle Cluster Size")
plt.ylabel("Euclidean Distance")
plt.tight_layout()
plt.show()

agg = AgglomerativeClustering(n_clusters=3, linkage="ward")
fleet_latest["Hierarchical_Cluster"] = agg.fit_predict(X_clust)
print("Cross-tabulation: K-Means vs Hierarchical Clusters:")
display(pd.crosstab(fleet_latest["KMeans_Cluster"], fleet_latest["Hierarchical_Cluster"]))"""
        ),
        md_cell(
            """---
## Custom EV Prediction & Cluster Assignment (Interactive Function)
Using the trained **Multiple Linear Regression**, **Logistic Regression**, **Decision Tree**, and **K-Means** models to predict `SoH_Pct`, `Actual_Range_km`, `Warranty Risk`, and `Fleet Cluster` for any new EV profile."""
        ),
        code_cell(
            """# Train dedicated SoH regressor alongside existing Range regressor, Classifiers & K-Means
soh_reg = LinearRegression().fit(Xm_tr.drop(columns=["SoH_Pct"]), df_encoded.loc[Xm_tr.index, "SoH_Pct"])
clust_scaler = StandardScaler().fit(fleet_latest[cluster_cols])

def predict_ev_profile(
    months_elapsed=36,
    charge_cycles=650,
    avg_temp_c=32.0,
    fast_charge_pct=65.0,
    dod_pct=75.0,
    nominal_capacity_kwh=50.3,
    rated_range_km=461.0,
    chemistry="NMC",
    climate="Hot",
):
    # 1. Build feature row for SoH & Classification
    row_clf = {col: 0 for col in clf_features}
    row_clf.update({
        "Months_Elapsed": months_elapsed,
        "Charge_Cycles": charge_cycles,
        "Avg_Ambient_Temp_C": avg_temp_c,
        "Fast_Charge_Pct": fast_charge_pct,
        "Depth_of_Discharge_Pct": dod_pct,
        "Nominal_Capacity_kWh": nominal_capacity_kwh,
        f"Battery_Chemistry_{chemistry}": 1,
        f"Climate_Zone_{climate}": 1,
    })
    X_new_clf = pd.DataFrame([row_clf])[clf_features]

    # 2. Predict SoH (%)
    row_soh = {col: 0 for col in Xm_tr.drop(columns=["SoH_Pct"]).columns}
    row_soh.update(row_clf)
    row_soh["Rated_Range_km"] = rated_range_km
    pred_soh = float(np.clip(soh_reg.predict(pd.DataFrame([row_soh])[Xm_tr.drop(columns=["SoH_Pct"]).columns])[0], 50.0, 100.0))

    # 3. Predict Driving Range (km)
    row_rng = dict(row_soh)
    row_rng["SoH_Pct"] = pred_soh
    pred_range = float(np.clip(mlr.predict(pd.DataFrame([row_rng])[mlr_cols])[0], 80.0, rated_range_km))

    # 4. Predict Warranty Risk (Logistic Regression + Decision Tree)
    prob_deg = float(log_reg.predict_proba(scaler_clf.transform(X_new_clf))[0][1])
    dt_flag = int(dt_clf.predict(X_new_clf)[0])
    status = "AT-RISK (SoH < 80%)" if (dt_flag == 1 or pred_soh < 80.0) else "HEALTHY"

    # 5. Assign K-Means Fleet Cluster
    range_ret_pct = (pred_range / rated_range_km) * 100.0
    X_new_cl = clust_scaler.transform([[charge_cycles, fast_charge_pct, avg_temp_c, pred_soh, range_ret_pct]])
    assigned_cluster = int(kmeans.predict(X_new_cl)[0])

    print("=== Custom EV Prediction Result ===")
    print(f"Input Profile : {chemistry} | {climate} Climate | {months_elapsed} Months | {charge_cycles} Cycles | {fast_charge_pct}% Fast Charge")
    print(f"Predicted SoH : {pred_soh:.2f}%")
    print(f"Predicted Range: {pred_range:.1f} km (Rated: {rated_range_km:.0f} km)")
    print(f"Warranty Status: {status} (Degradation Probability: {prob_deg*100:.1f}%)")
    print(f"K-Means Cluster: Cluster {assigned_cluster}")

# Example prediction (edit parameters above/below to test any EV!)
predict_ev_profile(
    months_elapsed=48,
    charge_cycles=950,
    avg_temp_c=35.0,
    fast_charge_pct=75.0,
    dod_pct=80.0,
    nominal_capacity_kwh=50.3,
    rated_range_km=461.0,
    chemistry="NMC",
    climate="Hot",
)"""
        ),
        md_cell(
            """---
## 12. Interactive Dashboard Visuals, Financial Impact & 5 Key Findings
Creating interactive **Plotly** visualizations, summarizing financial warranty exposure, and exporting `ev_cleaned_master.csv` for our **Streamlit Dashboard**."""
        ),
        code_cell(
            """# Interactive Plotly 1: SoH % Trajectory Over Time by Chemistry
trend_df = df_clean.groupby(["Months_Elapsed", "Battery_Chemistry"], as_index=False)[["SoH_Pct", "Actual_Range_km"]].mean()
fig1 = px.line(
    trend_df, x="Months_Elapsed", y="SoH_Pct", color="Battery_Chemistry", markers=True,
    title="Interactive: Average EV Battery SoH (%) Over Time by Chemistry",
    labels={"Months_Elapsed": "Vehicle Age (Months)", "SoH_Pct": "Mean State of Health (%)"}
)
fig1.add_hline(y=80, line_dash="dash", line_color="red", annotation_text="80% Warranty Threshold")
fig1.show()

# Interactive Plotly 2: Fleet Health & Range Retention Explorer (Latest Snapshot)
fig2 = px.scatter(
    fleet_latest, x="Charge_Cycles", y="SoH_Pct", color="Battery_Chemistry",
    size="Nominal_Capacity_kWh", hover_data=["Vehicle_ID", "Model", "Climate_Zone", "Actual_Range_km"],
    title="Interactive: Fleet SoH (%) vs Charge Cycles (Latest Snapshot)"
)
fig2.add_hline(y=80, line_dash="dash", line_color="red")
fig2.show()

# Financial / Warranty Exposure Summary
at_risk = fleet_latest[fleet_latest["Battery_Degraded"] == 1]
print(f"Total Vehicles in Fleet: {len(fleet_latest)}")
print(f"Vehicles Below 80% SoH (Warranty Risk): {len(at_risk)} ({len(at_risk)/len(fleet_latest)*100:.1f}%)")
print(f"Estimated Total Battery Replacement Cost Exposure: ${at_risk['Replacement_Cost_USD'].sum():,.0f}")
display(
    at_risk.groupby("Battery_Chemistry")["Replacement_Cost_USD"]
    .agg(["count", "sum", "mean"])
    .rename(columns={"count": "At_Risk_EVs", "sum": "Total_Exposure_USD", "mean": "Avg_Cost_USD"})
    .round(2)
)

# Export cleaned master dataset for Streamlit dashboard
df_clean.to_csv(data_dir / "ev_cleaned_master.csv", index=False)
print(f"Saved cleaned master dataset to {(data_dir / 'ev_cleaned_master.csv').resolve()}")"""
        ),
        md_cell(
            """### Five Data-Driven Findings (For Report & Presentation)
1. **Chemistry Matters Over Time:** LFP batteries consistently retain higher State of Health (`SoH %`) at 60 months than NMC and NCA chemistries under comparable usage.
2. **Fast Charging & Thermal Stress Accelerate Degradation:** High `Fast_Charge_Pct` combined with extreme `Hot` or `Cold` climate zones significantly increases the probability of dropping below the 80% warranty threshold.
3. **Predictable Linear Range Loss:** `Months_Elapsed` and `Charge_Cycles` strongly explain `SoH_Pct` decline, while Multiple Linear Regression accurately predicts `Actual_Range_km` using `Rated_Range_km`, `SoH_Pct`, and ambient temperature.
4. **High-Accuracy Warranty Risk Classification:** Both Logistic Regression and Decision Tree models reliably flag degraded batteries (`SoH < 80%`) using operational telemetry (`Charge_Cycles`, `Months_Elapsed`, `Fast_Charge_Pct`), enabling proactive fleet maintenance.
5. **Actionable Fleet Segmentation & Financial Impact:** K-Means and Hierarchical clustering separate the fleet into 3 distinct profiles (*Low-Wear Commuters*, *Moderate Mixed Fleet*, and *High-Stress Fast Chargers*), allowing operators to target warranty reserves toward the highest-risk segment."""
        ),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12.10",
            },
        },
        "cells": cells,
    }

    out_path = Path(__file__).resolve().parent.parent / "EV_Battery_Health_DAV_Mini_Project.ipynb"
    out_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Generated notebook: {out_path}")


if __name__ == "__main__":
    main()

