"""Streamlit Interactive Dashboard for EV Battery Health & Range Analytics (1BEC306)."""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(
    page_title="EV Battery Health & Range Analytics",
    page_icon="🔋",
    layout="wide",
)

DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "data" / "ev_cleaned_master.csv"


@st.cache_data
def load_data(uploaded_file) -> pd.DataFrame:
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    if DEFAULT_DATA_PATH.exists():
        return pd.read_csv(DEFAULT_DATA_PATH)
    st.error("Dataset not found. Please upload ev_cleaned_master.csv in the sidebar.")
    st.stop()


def main() -> None:
    st.title("🔋 EV Battery Health, Driving Range & Warranty Risk Dashboard")
    st.caption(
        "Data Analytics & Visualization (1BEC306) Mini Project | End-to-End EDA, "
        "Train/Test ML Modeling, Clustering & Financial Risk Analytics"
    )

    # Sidebar: File upload & interactive filters (Module 5.3)
    st.sidebar.header("📂 Data & Filters")
    uploaded = st.sidebar.file_uploader("Upload EV CSV (optional)", type=["csv"])
    df = load_data(uploaded)

    chemistries = sorted(df["Battery_Chemistry"].dropna().unique())
    climates = sorted(df["Climate_Zone"].dropna().unique())
    chargers = sorted(df["Primary_Charger"].dropna().unique())
    models = sorted(df["Model"].dropna().unique())

    sel_chem = st.sidebar.multiselect("Battery Chemistry", chemistries, default=chemistries)
    sel_climate = st.sidebar.multiselect("Climate Zone", climates, default=climates)
    sel_charger = st.sidebar.multiselect("Primary Charger", chargers, default=chargers)
    sel_model = st.sidebar.multiselect("EV Model", models, default=models)

    min_m, max_m = int(df["Months_Elapsed"].min()), int(df["Months_Elapsed"].max())
    sel_months = st.sidebar.slider("Vehicle Age (Months)", min_m, max_m, (min_m, max_m), step=6)

    filtered = df[
        df["Battery_Chemistry"].isin(sel_chem)
        & df["Climate_Zone"].isin(sel_climate)
        & df["Primary_Charger"].isin(sel_charger)
        & df["Model"].isin(sel_model)
        & df["Months_Elapsed"].between(sel_months[0], sel_months[1])
    ].copy()

    if filtered.empty:
        st.warning("No records match the selected filters. Please broaden your selection.")
        st.stop()

    # Latest snapshot per vehicle within filtered view
    latest_fleet = (
        filtered.sort_values("Months_Elapsed").groupby("Vehicle_ID").tail(1).reset_index(drop=True)
    )
    at_risk_fleet = latest_fleet[latest_fleet["Battery_Degraded"] == 1]

    # Top KPI Metric Cards
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("EVs in View", f"{filtered['Vehicle_ID'].nunique()}", f"{len(filtered)} logs")
    k2.metric("Mean Battery SoH", f"{filtered['SoH_Pct'].mean():.1f}%")
    k3.metric("Mean Driving Range", f"{filtered['Actual_Range_km'].mean():.0f} km")
    risk_pct = (len(at_risk_fleet) / max(1, len(latest_fleet))) * 100.0
    k4.metric("Warranty Risk (SoH < 80%)", f"{len(at_risk_fleet)} EVs", f"{risk_pct:.1f}% of fleet")
    k5.metric("Est. Replacement Exposure", f"${at_risk_fleet['Replacement_Cost_USD'].sum():,.0f}")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "📈 Time-Series Trends",
            "🔍 EDA & Correlations",
            "🤖 ML Models & Live Predictor",
            "🧩 Fleet Clustering",
            "📋 Data & 5 Key Findings",
        ]
    )

    # --- TAB 1: Time-Series Trends ---
    with tab1:
        c1, c2 = st.columns(2)
        trend_chem = filtered.groupby(["Months_Elapsed", "Battery_Chemistry"], as_index=False)[
            ["SoH_Pct", "Actual_Range_km"]
        ].mean()
        fig_soh = px.line(
            trend_chem,
            x="Months_Elapsed",
            y="SoH_Pct",
            color="Battery_Chemistry",
            markers=True,
            title="Battery State of Health (SoH %) Over Time by Chemistry",
            labels={"Months_Elapsed": "Vehicle Age (Months)", "SoH_Pct": "Mean SoH (%)"},
        )
        fig_soh.add_hline(y=80, line_dash="dash", line_color="red", annotation_text="80% Warranty Cutoff")
        c1.plotly_chart(fig_soh, use_container_width=True)

        trend_clim = filtered.groupby(["Months_Elapsed", "Climate_Zone"], as_index=False)[
            ["Actual_Range_km"]
        ].mean()
        fig_rng = px.line(
            trend_clim,
            x="Months_Elapsed",
            y="Actual_Range_km",
            color="Climate_Zone",
            markers=True,
            title="Mean Driving Range (km) Over Time by Climate Zone",
            labels={"Months_Elapsed": "Vehicle Age (Months)", "Actual_Range_km": "Mean Range (km)"},
        )
        c2.plotly_chart(fig_rng, use_container_width=True)

        fig_scat = px.scatter(
            filtered,
            x="Charge_Cycles",
            y="Range_Retention_Pct",
            color="Battery_Chemistry",
            hover_data=["Vehicle_ID", "Model", "Months_Elapsed", "SoH_Pct"],
            opacity=0.65,
            title="Range Retention (%) vs Cumulative Charge Cycles",
            labels={"Range_Retention_Pct": "Range Retention (%)", "Charge_Cycles": "Charge Cycles"},
        )
        st.plotly_chart(fig_scat, use_container_width=True)

    # --- TAB 2: EDA & Correlations ---
    with tab2:
        c1, c2 = st.columns(2)
        fig_hist = px.histogram(
            filtered, x="SoH_Pct", color="Battery_Chemistry", nbins=25, barmode="overlay",
            title="Distribution of Battery SoH (%)",
        )
        fig_hist.add_vline(x=80, line_dash="dash", line_color="red")
        c1.plotly_chart(fig_hist, use_container_width=True)

        fig_box = px.box(
            filtered, x="Climate_Zone", y="Actual_Range_km", color="Battery_Chemistry",
            title="Actual Driving Range (km) by Climate Zone & Chemistry",
        )
        c2.plotly_chart(fig_box, use_container_width=True)

        num_cols = [
            "Months_Elapsed", "Charge_Cycles", "Avg_Ambient_Temp_C",
            "Fast_Charge_Pct", "Depth_of_Discharge_Pct",
            "Internal_Resistance_mOhm", "SoH_Pct", "Actual_Range_km",
        ]
        corr = filtered[num_cols].corr().round(2)
        fig_heat = px.imshow(
            corr, text_auto=True, aspect="auto", color_continuous_scale="RdBu_r",
            title="Correlation Heatmap of EV Battery & Usage Features",
        )
        st.plotly_chart(fig_heat, use_container_width=True)

        st.subheader("Pivot Table: Mean SoH (%) by Chemistry & Primary Charger")
        pivot = pd.pivot_table(
            filtered, values="SoH_Pct", index="Battery_Chemistry", columns="Primary_Charger", aggfunc="mean"
        ).round(2)
        st.dataframe(pivot, use_container_width=True)

    # --- TAB 3: ML Models & Live Prediction ---
    with tab3:
        st.subheader("Train / Test Split Model Evaluation")
        test_size = st.slider("Test Split Ratio", 0.15, 0.35, 0.20, 0.05)

        df_ml = pd.get_dummies(
            df,
            columns=["Battery_Chemistry", "Climate_Zone", "Primary_Charger"],
            drop_first=False,
            dtype=int,
        )
        base_features = [
            "Months_Elapsed", "Charge_Cycles", "Avg_Ambient_Temp_C",
            "Fast_Charge_Pct", "Depth_of_Discharge_Pct", "Nominal_Capacity_kWh", "Rated_Range_km",
        ]
        dummy_cols = [
            c for c in df_ml.columns
            if c.startswith("Battery_Chemistry_") or c.startswith("Climate_Zone_")
        ]
        all_features = base_features + dummy_cols

        # Regression: Predict SoH_Pct & Actual_Range_km
        X = df_ml[all_features]
        y_soh = df_ml["SoH_Pct"]
        y_rng = df_ml["Actual_Range_km"]
        y_deg = df_ml["Battery_Degraded"]

        X_tr, X_te, ys_tr, ys_te, yr_tr, yr_te, yd_tr, yd_te = train_test_split(
            X, y_soh, y_rng, y_deg, test_size=test_size, random_state=42, stratify=y_deg
        )

        reg_soh = LinearRegression().fit(X_tr, ys_tr)
        ys_pred = reg_soh.predict(X_te)

        reg_rng = LinearRegression().fit(X_tr, yr_tr)
        yr_pred = reg_rng.predict(X_te)

        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_te_sc = scaler.transform(X_te)

        log_clf = LogisticRegression(max_iter=1000, random_state=42).fit(X_tr_sc, yd_tr)
        yd_pred_lr = log_clf.predict(X_te_sc)

        dt_clf = DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=42).fit(X_tr, yd_tr)
        yd_pred_dt = dt_clf.predict(X_te)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("SoH Linear Reg R²", f"{r2_score(ys_te, ys_pred):.3f}", f"RMSE: {np.sqrt(mean_squared_error(ys_te, ys_pred)):.2f}%")
        m2.metric("Range Linear Reg R²", f"{r2_score(yr_te, yr_pred):.3f}", f"RMSE: {np.sqrt(mean_squared_error(yr_te, yr_pred)):.1f} km")
        m3.metric("Logistic Reg Accuracy", f"{accuracy_score(yd_te, yd_pred_lr)*100:.1f}%", f"F1: {f1_score(yd_te, yd_pred_lr):.3f}")
        m4.metric("Decision Tree Accuracy", f"{accuracy_score(yd_te, yd_pred_dt)*100:.1f}%", f"F1: {f1_score(yd_te, yd_pred_dt):.3f}")

        p1, p2 = st.columns(2)
        fig_pred = px.scatter(
            x=yr_te, y=yr_pred, opacity=0.65,
            labels={"x": "Actual Range (km)", "y": "Predicted Range (km)"},
            title="Multiple Linear Regression: Actual vs Predicted Range (Test Set)",
        )
        fig_pred.add_shape(
            type="line", x0=yr_te.min(), y0=yr_te.min(), x1=yr_te.max(), y1=yr_te.max(),
            line=dict(color="red", dash="dash"),
        )
        p1.plotly_chart(fig_pred, use_container_width=True)

        cm = confusion_matrix(yd_te, yd_pred_dt)
        fig_cm = px.imshow(
            cm, text_auto=True, color_continuous_scale="Blues",
            x=["Healthy (0)", "Degraded (1)"], y=["Healthy (0)", "Degraded (1)"],
            title="Decision Tree Confusion Matrix (Test Set)",
        )
        p2.plotly_chart(fig_cm, use_container_width=True)

        # Live Interactive Predictor
        st.divider()
        st.subheader("🎯 Live EV Battery Health & Range Predictor")
        in1, in2, in3 = st.columns(3)
        in_months = in1.slider("Months Elapsed", 0, 72, 36, 3)
        in_cycles = in1.slider("Cumulative Charge Cycles", 0, 1800, 600, 25)
        in_fc = in1.slider("Fast Charge (%)", 0, 100, 40, 5)

        in_temp = in2.slider("Avg Ambient Temp (°C)", -10, 45, 25, 1)
        in_dod = in2.slider("Depth of Discharge (%)", 25, 95, 70, 5)
        in_cap = in2.selectbox("Nominal Battery Capacity (kWh)", [24.0, 40.5, 50.3, 60.5, 64.0, 75.0], index=2)

        in_rated = in3.slider("Rated Range (km)", 300, 600, 460, 10)
        in_chem = in3.selectbox("Battery Chemistry", ["LFP", "NMC", "NCA"])
        in_clim = in3.selectbox("Climate Zone", ["Temperate", "Hot", "Cold"])

        row_dict = {col: 0 for col in all_features}
        row_dict.update(
            {
                "Months_Elapsed": in_months,
                "Charge_Cycles": in_cycles,
                "Avg_Ambient_Temp_C": in_temp,
                "Fast_Charge_Pct": in_fc,
                "Depth_of_Discharge_Pct": in_dod,
                "Nominal_Capacity_kWh": in_cap,
                "Rated_Range_km": in_rated,
                f"Battery_Chemistry_{in_chem}": 1,
                f"Climate_Zone_{in_clim}": 1,
            }
        )
        input_df = pd.DataFrame([row_dict])[all_features]
        pred_soh = float(np.clip(reg_soh.predict(input_df)[0], 50.0, 100.0))
        pred_rng = float(np.clip(reg_rng.predict(input_df)[0], 80.0, in_rated))
        pred_risk = int(dt_clf.predict(input_df)[0])
        pred_prob = float(log_clf.predict_proba(scaler.transform(input_df))[0][1])

        r1, r2, r3 = st.columns(3)
        r1.metric("Predicted Battery SoH", f"{pred_soh:.1f}%")
        r2.metric("Predicted Driving Range", f"{pred_rng:.0f} km")
        status_label = "⚠️ At-Risk (SoH < 80%)" if (pred_risk == 1 or pred_soh < 80) else "✅ Healthy"
        r3.metric("Warranty Risk Status", status_label, f"Degradation Prob: {pred_prob*100:.1f}%")

    # --- TAB 4: Fleet Clustering ---
    with tab4:
        k_val = st.slider("Number of K-Means Clusters (K)", 2, 6, 3)
        cluster_cols = ["Charge_Cycles", "Fast_Charge_Pct", "Avg_Ambient_Temp_C", "SoH_Pct", "Range_Retention_Pct"]
        X_cl = StandardScaler().fit_transform(latest_fleet[cluster_cols])

        km = KMeans(n_clusters=k_val, random_state=42, n_init=10)
        latest_fleet["Cluster"] = km.fit_predict(X_cl).astype(str)

        pca_2d = PCA(n_components=2, random_state=42).fit_transform(X_cl)
        latest_fleet["PC1"] = pca_2d[:, 0]
        latest_fleet["PC2"] = pca_2d[:, 1]

        c1, c2 = st.columns(2)
        fig_cl = px.scatter(
            latest_fleet, x="PC1", y="PC2", color="Cluster",
            hover_data=["Vehicle_ID", "Model", "Battery_Chemistry", "SoH_Pct", "Fast_Charge_Pct"],
            title=f"K-Means Fleet Segmentation (K={k_val}, PCA 2D)",
        )
        c1.plotly_chart(fig_cl, use_container_width=True)

        inertias = [KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_cl).inertia_ for k in range(1, 8)]
        fig_elb = px.line(
            x=list(range(1, 8)), y=inertias, markers=True,
            labels={"x": "Number of Clusters (K)", "y": "Inertia (WCSS)"},
            title="Elbow Method for Optimal K",
        )
        c2.plotly_chart(fig_elb, use_container_width=True)

        st.subheader("Cluster Profiles (Mean Values)")
        st.dataframe(
            latest_fleet.groupby("Cluster")[cluster_cols + ["Battery_Degraded", "Replacement_Cost_USD"]]
            .mean()
            .round(2),
            use_container_width=True,
        )

    # --- TAB 5: Data & 5 Key Findings ---
    with tab5:
        st.subheader("Five Data-Driven Findings")
        st.markdown(
            """
1. **Chemistry Longevity:** LFP batteries consistently retain higher State of Health (`SoH %`) over 60 months compared to NMC and NCA chemistries under similar usage.
2. **Fast-Charging & Thermal Stress:** High `Fast_Charge_Pct` combined with extreme `Hot` or `Cold` climates accelerates capacity fade and increases warranty-claim probability (`SoH < 80%`).
3. **Predictable Range Degradation:** `Months_Elapsed` and `Charge_Cycles` strongly explain `SoH_Pct` loss, and Multiple Linear Regression accurately forecasts `Actual_Range_km`.
4. **Reliable Risk Classification:** Logistic Regression and Decision Tree classifiers accurately flag at-risk batteries (`SoH < 80%`) from operational telemetry alone.
5. **Actionable Fleet Segmentation:** K-Means clustering separates the EV fleet into distinct wear profiles, enabling proactive warranty reserve planning.
            """
        )
        st.subheader("Filtered Dataset Preview")
        st.dataframe(filtered.head(50), use_container_width=True)
        st.download_button(
            "Download Filtered CSV",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="ev_filtered_analytics.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()

