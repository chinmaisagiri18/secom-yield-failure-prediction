# Tableau dashboard: production yield risk

Run `make tableau` to copy the result tables into `tableau/data/`, then connect Tableau Public to them.

| File | Grain | Sheet |
|---|---|---|
| `test_lot_scores.csv` | test lot | Risk ranking: lots sorted by `score`, colour by `fail`, reference band for the inspected share |
| `spc_points.csv` | lot x sensor | Control chart: `timestamp` vs `value`, reference lines from `centre`, `ucl`, `lcl`; colour by `fail`; filter `sensor` (single-value dropdown) |
| `spc_summary.csv` | sensor | Lift table: fail rate when the sensor signals vs not |
| `sensor_importance.csv` | sensor | Top 15 bar chart with `importance_std` as an error band |
| `cost_sensitivity.csv` | cost ratio | Line chart: model cost vs best no-model cost |
| `model_comparison.csv`, `cv_folds.csv` | model / fold | Dot plot of PR-AUC per fold by model |

Dashboard layout (1200 x 800): KPIs on top (PR-AUC, failures caught at 10% capacity, cost saving), control chart with the
sensor filter in the middle, importance and lift on the right, cost sensitivity at the bottom. Add a parameter
`Inspect share` (0 to 1) and a calculated field `Flag = RANK_PERCENTILE(SUM([Score])) >= 1 - [Inspect share]` on the risk
ranking so a viewer can try other inspection budgets.
