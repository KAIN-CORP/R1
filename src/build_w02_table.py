import csv
import json
from pathlib import Path

def main():
    res_dir = Path("results")
    base = json.loads((res_dir / "W02_baselines_tmp.json").read_text(encoding="utf-8"))
    ema = json.loads((res_dir / "W02_ema_ablation.json").read_text(encoding="utf-8"))

    rows = [
        {
            "model": "Nominal_WhiteBox_ODE",
            "val_rmse": base["nominal_white_box"]["val_rmse"],
            "load_rmse": base["nominal_white_box"]["load_rmse"],
            "load_fa_p99_pct": base["nominal_white_box"]["load_fa_p99"],
            "drift_rmse": base["nominal_white_box"]["drift_rmse"],
            "drift_det_p99_pct": base["nominal_white_box"]["drift_det_p99"],
            "notes": "Known buck equations only; zero learned parameters",
        },
        {
            "model": "Pure_BlackBox_NeuralODE",
            "val_rmse": base["pure_black_box_node"]["val_rmse"],
            "load_rmse": base["pure_black_box_node"]["load_rmse"],
            "load_fa_p99_pct": base["pure_black_box_node"]["load_fa_p99"],
            "drift_rmse": base["pure_black_box_node"]["drift_rmse"],
            "drift_det_p99_pct": base["pure_black_box_node"]["drift_det_p99"],
            "notes": "High val RMSE (0.0720) inflates p99 threshold, hiding drift (1.27%)",
        },
        {
            "model": "Residual_RK4_Raw_alpha1.0",
            "val_rmse": 0.0101,
            "load_rmse": 0.0161,
            "load_fa_p99_pct": ema["alpha_1.0"]["load_fa_pct"],
            "drift_rmse": 0.0186,
            "drift_det_p99_pct": ema["alpha_1.0"]["drift_det_pct"],
            "notes": "Matches nominal accuracy; load step still triggers 24.05% FA",
        },
        {
            "model": "Residual_RK4_EMA_alpha0.25",
            "val_rmse": 0.0101,
            "load_rmse": 0.0161,
            "load_fa_p99_pct": ema["alpha_0.25"]["load_fa_pct"],
            "drift_rmse": 0.0186,
            "drift_det_p99_pct": ema["alpha_0.25"]["drift_det_pct"],
            "notes": "FAILED hypothesis: EMA shrinks healthy p99 threshold, spiking load FA to 92.41%",
        },
    ]

    out_csv = res_dir / "W02_baseline_table.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("Saved results/W02_baseline_table.csv:\n")
    for r in rows:
        print(f"{r['model']:28s} | Val={r['val_rmse']:.4f} | LoadFA={r['load_fa_p99_pct']:6.2f}% | DriftDet={r['drift_det_p99_pct']:6.2f}%")

if __name__ == "__main__":
    main()
