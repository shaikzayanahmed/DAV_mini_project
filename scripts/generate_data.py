"""Generate realistic EV fleet and time-series battery health datasets."""
from pathlib import Path
import numpy as np
import pandas as pd


def main() -> None:
    rng = np.random.default_rng(42)
    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Vehicle metadata (120 EVs)
    models = [
        ("Tata Tiago EV", "LFP", 24.0, 315, 4200),
        ("Tata Nexon EV Max", "LFP", 40.5, 437, 6500),
        ("MG ZS EV", "NMC", 50.3, 461, 8200),
        ("BYD Atto 3", "LFP", 60.5, 521, 9500),
        ("Hyundai Kona EV", "NMC", 64.0, 484, 10200),
        ("Tesla Model 3 LR", "NCA", 75.0, 560, 12500),
    ]
    climates = ["Temperate", "Hot", "Cold"]
    chargers = ["Home_AC", "Mixed", "DC_Fast"]

    n_vehicles = 120
    vehicle_rows = []
    for i in range(1, n_vehicles + 1):
        model_name, chem, cap, rated_range, rep_cost = models[rng.integers(0, len(models))]
        climate = rng.choice(climates, p=[0.45, 0.35, 0.20])
        charger = rng.choice(chargers, p=[0.40, 0.35, 0.25])
        vehicle_rows.append(
            {
                "Vehicle_ID": f"EV_{i:03d}",
                "Model": model_name,
                "Battery_Chemistry": chem,
                "Nominal_Capacity_kWh": cap,
                "Rated_Range_km": rated_range,
                "Climate_Zone": climate,
                "Primary_Charger": charger,
                "Replacement_Cost_USD": rep_cost,
            }
        )

    vehicles_df = pd.DataFrame(vehicle_rows)
    vehicles_df.to_csv(out_dir / "ev_vehicles.csv", index=False)

    # 2. Time-series battery logs (12 snapshots per vehicle: 0 to 66 months)
    months_grid = np.arange(0, 66, 6)  # 0, 6, 12, ..., 60 (11) -> let's do 0..66 step 6 (12 points)
    log_rows = []
    log_counter = 1

    chem_deg_factor = {"LFP": 0.72, "NMC": 1.00, "NCA": 1.15}
    climate_base_temp = {"Temperate": 22.0, "Hot": 35.0, "Cold": 4.0}

    for _, v in vehicles_df.iterrows():
        # Per-vehicle usage intensity
        monthly_cycles = rng.uniform(10.0, 26.0)
        if v["Primary_Charger"] == "Home_AC":
            base_fc = rng.uniform(5.0, 20.0)
        elif v["Primary_Charger"] == "Mixed":
            base_fc = rng.uniform(25.0, 55.0)
        else:
            base_fc = rng.uniform(60.0, 92.0)

        base_dod = rng.uniform(45.0, 88.0)

        for m in months_grid:
            cycles = int(round(m * monthly_cycles + rng.normal(0, 5)))
            cycles = max(0, cycles)

            fc_pct = float(np.clip(base_fc + rng.normal(0, 4.0), 0.0, 98.0))
            dod_pct = float(np.clip(base_dod + rng.normal(0, 5.0), 25.0, 96.0))
            temp_c = float(climate_base_temp[v["Climate_Zone"]] + rng.normal(0, 4.5))

            # Thermal stress penalty above 30C or below 8C
            thermal_stress = max(0.0, temp_c - 28.0) * 0.14 + max(0.0, 10.0 - temp_c) * 0.08
            c_factor = chem_deg_factor[v["Battery_Chemistry"]]

            # Realistic SoH degradation over time & cycles
            soh_loss = (
                0.11 * m * c_factor
                + 0.011 * cycles * c_factor
                + 0.045 * (fc_pct / 100.0) * m
                + 0.03 * thermal_stress * (m / 12.0 + 0.5)
                + 0.015 * ((dod_pct - 50.0) / 10.0) * (m / 12.0)
            )
            soh_pct = float(np.clip(100.0 - soh_loss + rng.normal(0, 0.7), 62.0, 100.0))
            if m == 0:
                soh_pct = float(np.clip(99.5 + rng.normal(0, 0.3), 98.5, 100.0))

            # Internal resistance rises as SoH drops
            internal_res = float(
                np.clip(18.0 + (100.0 - soh_pct) * 0.85 + rng.normal(0, 0.9), 15.0, 65.0)
            )

            # Real-world range depends on Rated_Range, SoH, and ambient temperature efficiency
            temp_eff = 1.0 - max(0.0, 15.0 - temp_c) * 0.008 - max(0.0, temp_c - 32.0) * 0.004
            actual_range = float(
                np.clip(
                    v["Rated_Range_km"] * (soh_pct / 100.0) * temp_eff + rng.normal(0, 7.0),
                    120.0,
                    v["Rated_Range_km"] * 1.02,
                )
            )

            degraded_flag = 1 if soh_pct < 80.0 else 0

            log_rows.append(
                {
                    "Log_ID": f"LOG_{log_counter:04d}",
                    "Vehicle_ID": v["Vehicle_ID"],
                    "Months_Elapsed": int(m),
                    "Charge_Cycles": cycles,
                    "Avg_Ambient_Temp_C": round(temp_c, 2),
                    "Fast_Charge_Pct": round(fc_pct, 2),
                    "Depth_of_Discharge_Pct": round(dod_pct, 2),
                    "Internal_Resistance_mOhm": round(internal_res, 2),
                    "SoH_Pct": round(soh_pct, 2),
                    "Actual_Range_km": round(actual_range, 2),
                    "Battery_Degraded": degraded_flag,
                }
            )
            log_counter += 1

    logs_df = pd.DataFrame(log_rows)

    # Inject realistic data quality issues for Exp 2, 4, 5
    # A) Missing values (~3% across selected columns, keeping Months_Elapsed & target intact mostly)
    for col, frac in [
        ("Avg_Ambient_Temp_C", 0.03),
        ("Fast_Charge_Pct", 0.03),
        ("Internal_Resistance_mOhm", 0.035),
        ("SoH_Pct", 0.025),
    ]:
        # Avoid dropping month 0 SoH so forward-fill always has a valid prior value
        eligible_idx = logs_df.index[logs_df["Months_Elapsed"] > 0] if col == "SoH_Pct" else logs_df.index
        miss_idx = rng.choice(eligible_idx, size=int(len(logs_df) * frac), replace=False)
        logs_df.loc[miss_idx, col] = np.nan

    # B) Sensor outliers (~1.5% in Actual_Range_km and Avg_Ambient_Temp_C)
    outlier_range_idx = rng.choice(logs_df.index, size=18, replace=False)
    logs_df.loc[outlier_range_idx[:10], "Actual_Range_km"] *= 1.85
    logs_df.loc[outlier_range_idx[10:], "Actual_Range_km"] *= 0.35

    outlier_temp_idx = rng.choice(logs_df.dropna(subset=["Avg_Ambient_Temp_C"]).index, size=10, replace=False)
    logs_df.loc[outlier_temp_idx[:5], "Avg_Ambient_Temp_C"] = rng.uniform(62.0, 85.0, size=5).round(2)
    logs_df.loc[outlier_temp_idx[5:], "Avg_Ambient_Temp_C"] = rng.uniform(-38.0, -22.0, size=5).round(2)

    # C) Duplicate rows (15 exact duplicates)
    dup_rows = logs_df.sample(n=15, random_state=42)
    logs_df = pd.concat([logs_df, dup_rows], ignore_index=True)

    logs_df.to_csv(out_dir / "ev_battery_logs.csv", index=False)
    print(f"Saved {len(vehicles_df)} vehicles to {out_dir / 'ev_vehicles.csv'}")
    print(f"Saved {len(logs_df)} log rows to {out_dir / 'ev_battery_logs.csv'}")


if __name__ == "__main__":
    main()

