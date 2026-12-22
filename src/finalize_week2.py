import csv
import json
from pathlib import Path
import numpy as np


def main():
    res = Path("results")
    base = json.loads((res / "W02_baselines_tmp.json").read_text(encoding="utf-8"))
    ema = json.loads((res / "W02_ema_ablation.json").read_text(encoding="utf-8"))
    ch = json.loads((res / "W02_channel_attribution.json").read_text(encoding="utf-8"))

    summary_rows = [
        {
            "variant": "Nominal_WhiteBox_ODE",
            "load_fa_p99_pct": base["nominal_white_box"]["load_fa_p99"],
            "drift_det_p99_pct": base["nominal_white_box"]["drift_det_p99"],
            "status": "baseline_reference",
        },
        {
            "variant": "Pure_BlackBox_NeuralODE",
            "load_fa_p99_pct": base["pure_black_box_node"]["load_fa_p99"],
            "drift_det_p99_pct": base["pure_black_box_node"]["drift_det_p99"],
            "status": "underfit_high_val_rmse_0.0720",
        },
        {
            "variant": "Residual_RK4_Raw_alpha1.0",
            "load_fa_p99_pct": ema["alpha_1.0"]["load_fa_pct"],
            "drift_det_p99_pct": ema["alpha_1.0"]["drift_det_pct"],
            "status": "starter_residual_baseline",
        },
        {
            "variant": "Residual_RK4_EMA_alpha0.25",
            "load_fa_p99_pct": ema["alpha_0.25"]["load_fa_pct"],
            "drift_det_p99_pct": ema["alpha_0.25"]["drift_det_pct"],
            "status": "rejected_worse_false_alarms",
        },
        {
            "variant": "Channel_iL_Only",
            "load_fa_p99_pct": ch["iL_channel_only"]["load_fa_pct"],
            "drift_det_p99_pct": ch["iL_channel_only"]["drift_det_pct"],
            "status": "lower_load_fa_than_vC",
        },
        {
            "variant": "Channel_vC_Only",
            "load_fa_p99_pct": ch["vC_channel_only"]["load_fa_pct"],
            "drift_det_p99_pct": ch["vC_channel_only"]["drift_det_pct"],
            "status": "high_load_fa_91.14pct",
        },
    ]

    out_path = res / "W02_final_summary.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print("Week 2 Final Summary (results/W02_final_summary.csv):")
    for r in summary_rows:
        print(f"  {r['variant']:28s} | LoadFA={r['load_fa_p99_pct']:6.2f}% | DriftDet={r['drift_det_p99_pct']:6.2f}% | {r['status']}")


if __name__ == "__main__":
    main()
