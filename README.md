# 🔋 EV Battery Health, Driving Range & Warranty Risk Analytics

An end-to-end **Data Analytics & Visualization (`1BEC306`)** mini project analyzing Electric Vehicle (EV) battery State of Health ($\text{SoH}\%$), driving range degradation over time, warranty failure risk ($\text{SoH} < 80\%$), and fleet segmentation.

---

## 📌 Problem Statement
EV adoption and fleet economics depend heavily on battery longevity and predictable driving range. Over time, batteries degrade due to vehicle age (`Months_Elapsed`), cumulative `Charge_Cycles`, frequent DC fast charging (`Fast_Charge_Pct`), extreme ambient temperatures, and battery chemistry (`LFP`, `NMC`, `NCA`).  

This project builds a complete pipeline—from raw telemetry wrangling and statistical hypothesis testing to predictive ML models, fleet clustering, and an interactive **Streamlit** dashboard.

---

## 📁 Project Structure
```text
dav_mini_project/
├── app.py                                   # Interactive Streamlit web dashboard
├── EV_Battery_Health_DAV_Mini_Project.ipynb # End-to-end Google Colab notebook
├── EV_Battery_Health_Project_Guide.pdf      # Concise 2-page project & viva guide
├── requirements.txt                         # Python dependencies
├── data/
│   ├── ev_vehicles.csv                      # 120 EVs (model, chemistry, capacity, cost)
│   ├── ev_battery_logs.csv                  # 1,335 longitudinal logs (0–60 months)
│   └── ev_cleaned_master.csv                # Cleaned & feature-engineered dataset
└── scripts/
    ├── generate_data.py                     # Generates raw EV & telemetry CSVs
    ├── build_notebook.py                    # Builds the Google Colab .ipynb
    └── generate_pdf.py                      # Generates the 2-page PDF guide
```

---

## ⚙️ Prerequisites & Installation

1. **Python 3.10+** (tested on Python 3.12).
2. **Clone the repository:**
   ```bash
   git clone https://github.com/shaikzayanahmed/DAV_mini_project.git
   cd DAV_mini_project
   ```
3. **(Recommended) Create & activate a virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
4. **Install all required packages:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Packages installed: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scipy`, `scikit-learn`, `plotly`, `streamlit`.)*

---

## 🚀 How to Run the Streamlit Dashboard

From the project root (`DAV_mini_project`), run:
```bash
streamlit run app.py
```
Your browser will open automatically (usually at `http://localhost:8501`).

### Dashboard Features
- **Sidebar Controls:** Optional CSV upload (`st.file_uploader`), filters for **Battery Chemistry**, **Climate Zone**, **Primary Charger**, **EV Model**, and **Vehicle Age (Months)**.
- **KPI Metric Cards:** EVs in view, Mean Battery SoH (`%`), Mean Driving Range (`km`), Warranty Risk (`SoH < 80%`), and Estimated Replacement Exposure (`$`).
- **5 Interactive Tabs:**
  1. **Time-Series Trends:** SoH (`%`) & Range (`km`) trajectories over time.
  2. **EDA & Correlations:** Histograms, box plots, correlation heatmap, and pivot table.
  3. **ML Models & Live Predictor (`train_test_split`):** Adjustable train/test split, Multiple Linear Regression ($R^2$, RMSE), Logistic Regression & Decision Tree metrics, and a live EV predictor.
  4. **Fleet Clustering:** K-Means ($K=2..6$), Elbow Method, and 2D PCA cluster visualization.
  5. **Data & 5 Key Findings:** Filtered data preview, CSV download, and summary findings.

---

## 📓 How to Run the Google Colab Notebook

1. Open [Google Colab](https://colab.research.google.com/).
2. Click **File → Upload notebook** and select `EV_Battery_Health_DAV_Mini_Project.ipynb`.
3. Run the first **Setup** cell — when prompted with **Choose Files**, upload both raw files:
   - `data/ev_vehicles.csv`
   - `data/ev_battery_logs.csv`
4. Click **Runtime → Run all** to execute the full pipeline (wrangling, EDA, preprocessing, outlier capping, PCA, Regression, Classification, K-Means, Hierarchical Clustering, custom EV prediction, and Plotly charts).

---

## 📊 Key Findings
1. **Chemistry Longevity:** LFP batteries retain significantly higher SoH (`%`) over 60 months than NMC and NCA under comparable usage.
2. **Fast Charging & Thermal Stress:** High `Fast_Charge_Pct` combined with `Hot` or `Cold` climates accelerates degradation and warranty risk.
3. **Predictable Range Loss:** Vehicle age and charge cycles strongly explain SoH decline ($R^2 \approx 0.83$), and Multiple Linear Regression accurately forecasts driving range.
4. **Accurate Risk Classification:** Logistic Regression (`98.5%`) and Decision Tree (`99.2%`) reliably flag degraded batteries (`SoH < 80%`).
5. **Financial Warranty Exposure:** `38` of `120` EVs (`31.7%`) fall below `80%` SoH by month 60, representing `\$408,000` in estimated replacement exposure.
