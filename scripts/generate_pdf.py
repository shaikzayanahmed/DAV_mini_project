"""Generate a concise, viva-ready PDF guide for the DAV Mini Project."""
from pathlib import Path
from fpdf import FPDF


class ProjectPDF(FPDF):
    def header(self):
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(100, 110, 120)
            self.cell(0, 6, "1BEC306 Data Analytics & Visualization | EV Battery Health & Range Mini Project", align="R")
            self.ln(7)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")

    def section_title(self, title: str):
        self.ln(3)
        self.set_font("Helvetica", "B", 12)
        self.set_fill_color(230, 240, 250)
        self.set_text_color(20, 55, 100)
        self.cell(0, 8, f"  {title}", fill=True, ln=True)
        self.ln(2)

    def body_text(self, text: str):
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(30, 30, 30)
        self.multi_cell(0, 5, text)
        self.ln(1.5)

    def bullet(self, lead: str, text: str):
        self.set_font("Helvetica", "B", 9.5)
        self.set_text_color(25, 25, 25)
        self.write(5, f"- {lead}: ")
        self.set_font("Helvetica", "", 9.5)
        self.multi_cell(0, 5, text)
        self.ln(0.5)

    def code_block(self, code: str):
        self.set_font("Courier", "", 8)
        self.set_fill_color(245, 247, 250)
        self.set_text_color(35, 45, 60)
        self.set_draw_color(200, 210, 220)
        self.multi_cell(0, 4.2, code.strip(), border=1, fill=True)
        self.ln(2)


def main() -> None:
    pdf = ProjectPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Cover / Header Banner
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(15, 50, 95)
    pdf.multi_cell(0, 8, "EV Battery Health, Driving Range & Warranty Risk Analytics Over Time", align="L")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(80, 90, 100)
    pdf.cell(0, 6, "Course: Data Analytics and Visualization (1BEC306) | Mini Project Guide", ln=True)
    pdf.ln(3)

    # 1. Problem Statement & Overview
    pdf.section_title("1. Problem Statement & Project Overview")
    pdf.body_text(
        "Electric Vehicle (EV) adoption and fleet economics depend heavily on battery longevity (State of Health, SoH %) "
        "and predictable real-world driving range (km). Over time, EV batteries degrade due to vehicle age (months), "
        "cumulative charge cycles, frequent DC fast charging, extreme ambient temperatures, and battery chemistry "
        "(LFP, NMC, NCA). When SoH drops below 80%, the battery is considered degraded and triggers warranty replacement."
    )
    pdf.bullet("What We Are Building", "An end-to-end analytics pipeline in Google Colab plus an interactive Streamlit web dashboard (app.py) for live filtering, ML prediction, and fleet risk monitoring.")
    pdf.bullet("Datasets Used", "ev_vehicles.csv (120 EVs: model, chemistry, capacity kWh, rated range, climate, charger, replacement cost $) merged with ev_battery_logs.csv (1,335 longitudinal telemetry logs from 0 to 60 months with realistic missing values, duplicates, and outliers).")

    # 2. Experiments 1-3
    pdf.section_title("2. Data Foundations, Wrangling & Exploratory Analysis")
    pdf.body_text(
        "What Happens: We start with NumPy/Pandas array & DataFrame basics, then load both CSVs, remove 15 exact "
        "duplicates (1,335 -> 1,320 rows), merge on Vehicle_ID, and compute descriptive stats, GroupBy summaries, and "
        "Pivot Tables. Next, we visualize distributions, box plots, time-series degradation, and correlation heatmaps, "
        "and run Welch's t-test & Chi-Square hypothesis tests."
    )
    pdf.code_block(
        """# Drop duplicates & merge metadata with time-series logs
logs_df = logs_df.drop_duplicates().reset_index(drop=True)
df = pd.merge(logs_df, vehicles_df, on="Vehicle_ID", how="inner")
pivot_soh = pd.pivot_table(df, values="SoH_Pct", index="Battery_Chemistry", columns="Primary_Charger", aggfunc="mean")

# Hypothesis test (LFP vs NCA State of Health)
t_stat, p_val = stats.ttest_ind(lfp_soh, nca_soh, equal_var=False)  # p = 1.59e-13 (highly significant)"""
    )

    # 3. Preprocessing, Outliers & PCA
    pdf.section_title("3. Data Preprocessing, Outlier Treatment & PCA")
    pdf.body_text(
        "What Happens: Real telemetry has missing sensor readings and spikes. We sort by Vehicle_ID and "
        "Months_Elapsed, apply Forward Fill (ffill) per vehicle for time-series SoH_Pct, Mean imputation for temperature, "
        "Median imputation for skewed charging/resistance columns, and One-Hot Encoding for categoricals. Next, we "
        "detect outliers via IQR & Z-score (|Z| > 3) and cap them using IQR Winsorization. Finally, we engineer "
        "Range_Retention_Pct & Cycles_Per_Month, scale features, and reduce 7 dimensions to 2 Principal Components (55.77% variance)."
    )
    pdf.code_block(
        """# Time-series Forward Fill per vehicle + Mean/Median imputation
df_clean["SoH_Pct"] = df_clean.groupby("Vehicle_ID")["SoH_Pct"].ffill()
df_clean["Avg_Ambient_Temp_C"] = df_clean["Avg_Ambient_Temp_C"].fillna(df_clean["Avg_Ambient_Temp_C"].mean())

# IQR Outlier Capping
q1, q3 = s.quantile(0.25), s.quantile(0.75)
iqr = q3 - q1
df_clean[col] = df_clean[col].clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)

# Standardization & PCA
X_std = StandardScaler().fit_transform(df_clean[pca_features])
X_pca = PCA(n_components=2, random_state=42).fit_transform(X_std)"""
    )

    # 4. Predictive ML Models
    pdf.section_title("4. Predictive ML Models & Train/Test Split")
    pdf.body_text(
        "What Happens: We split the cleaned data (80% train / 20% test) to prevent overfitting and evaluate four models:\n"
        "- Simple Linear Regression: Months -> SoH % (Slope = -0.29%/month, R2 = 0.8308, RMSE = 2.67%).\n"
        "- Multiple Linear Regression: Predicts Actual_Range_km from age, cycles, SoH, temp, and rated range (R2 = 0.8253, RMSE = 31.10 km).\n"
        "- Logistic Regression: Classifies Battery_Degraded (SoH < 80%) with 98.48% test accuracy (F1 = 0.85, 5-fold CV = 98.86%).\n"
        "- Decision Tree: Interpretable tree (max_depth=4) achieving 99.24% test accuracy (F1 = 0.92)."
    )
    pdf.code_block(
        """# Train/Test Split, Regression & Classification
X_tr, X_te, y_tr, y_te = train_test_split(X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf)
mlr = LinearRegression().fit(Xm_tr, ym_tr)                          # Range prediction
log_reg = LogisticRegression(max_iter=1000).fit(Xc_tr_sc, yc_tr)    # Risk probability
dt_clf = DecisionTreeClassifier(max_depth=4, min_samples_leaf=10).fit(Xc_tr, yc_tr)"""
    )

    # 5. Clustering & Streamlit
    pdf.section_title("5. Fleet Clustering, Financial Impact & Streamlit Dashboard")
    pdf.body_text(
        "What Happens: Using each EV's latest snapshot (120 vehicles), K-Means (with Elbow Method, K=3) and Hierarchical "
        "Clustering (Ward Dendrogram) segment the fleet into Low-Wear Commuters, Moderate Mixed Fleet, and High-Stress Fast "
        "Chargers. A custom predict_ev_profile() function predicts SoH, Range, Warranty Risk, and Cluster for any new EV. "
        "Finally, app.py serves an interactive Streamlit dashboard with CSV upload, sidebar filters, KPI cards, Plotly charts, "
        "and a live ML predictor."
    )
    pdf.code_block(
        """# K-Means & Hierarchical Clustering
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
fleet_latest["KMeans_Cluster"] = kmeans.fit_predict(X_clust)
Z = linkage(X_clust, method="ward")  # Dendrogram for Agglomerative Clustering

# Run Streamlit Dashboard locally:
# streamlit run app.py"""
    )

    # 6. Five Key Findings
    pdf.section_title("6. Five Data-Driven Findings (For Viva & Report)")
    pdf.bullet("1. Chemistry Longevity", "LFP batteries retain significantly higher SoH (%) over 60 months than NMC and NCA under comparable usage (Welch's t-test p < 0.001).")
    pdf.bullet("2. Fast Charging & Thermal Stress", "High Fast_Charge_Pct combined with Hot or Cold climate zones accelerates degradation and raises warranty failure risk.")
    pdf.bullet("3. Predictable Range Loss", "Vehicle age and charge cycles strongly explain SoH decline (R2 = 0.83), and Multiple Linear Regression accurately predicts driving range.")
    pdf.bullet("4. High-Accuracy Risk Flagging", "Logistic Regression (98.5%) and Decision Tree (99.2%) reliably identify degraded batteries (SoH < 80%) from operational telemetry.")
    pdf.bullet("5. Financial Warranty Exposure", "38 of 120 EVs (31.7%) drop below 80% SoH by month 60, representing $408,000 in estimated battery replacement cost exposure.")

    out_path = Path(__file__).resolve().parent.parent / "EV_Battery_Health_Project_Guide.pdf"
    pdf.output(str(out_path))
    print(f"Generated PDF: {out_path} ({pdf.page_no()} pages)")


if __name__ == "__main__":
    main()

