"""Copy the result tables Tableau needs into tableau/data/."""
import shutil
from pathlib import Path

SRC, DST = Path("results"), Path("tableau/data")
FILES = ["test_lot_scores.csv", "sensor_importance.csv", "spc_points.csv", "spc_summary.csv",
         "model_comparison.csv", "cost_sensitivity.csv", "cv_folds.csv"]

if __name__ == "__main__":
    DST.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        shutil.copy(SRC / f, DST / f)
    print(f"copied {len(FILES)} files to {DST}")
