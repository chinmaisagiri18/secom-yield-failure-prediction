# SECOM production yield: which lots will fail, and which sensors to watch

**Live dashboard:** [Tableau Public](https://public.tableau.com/views/SECOM_Yield/SECOMYieldDashboard)

A semiconductor fab records 590 process sensors for every production lot, and about 7% of lots fail final test.
This project asks the questions a quality team would ask about that data:

1. **Can process data flag a failing lot before final test?** And is it worth acting on, given that inspection costs money?
2. **Which sensors carry the signal**, and how would quality monitor them on the line?

> **Status:** run on the real UCI SECOM data (1,567 lots, 590 sensors, 6.6% failing). CI runs the same code on a synthetic fixture.

## Findings

- **A random forest ranked best** in time-ordered cross-validation (PR-AUC 0.15 ± 0.11, against 0.06 with no model).
  On the held-out most recent 313 lots it scored PR-AUC 0.13 against 0.05.
- **It's useful as a decision tool, not a production model.** Inspecting the riskiest 10% of lots catches 24% of
  failures (10% at random). At a 20:1 cost ratio, the policy chosen on earlier lots (inspect the riskiest 43%)
  caught 11 of 17 failures and cost 19% less than the better of inspect-all or inspect-none.
- **No single sensor works as an alarm.** The control charts for the model's top sensors show failure-rate lifts
  of about 0.2x to 1.4x when they signal. What signal there is comes from combinations of sensors.
- Results vary a lot between CV folds, so treat the lift as directional. `make report` writes `docs/findings.md`.

## Approach

| Step | Choice | Why |
|---|---|---|
| Split | Last 20% of lots (by timestamp) held out; expanding-window CV on the first 80% | Process data drifts. A random split leaks the future and overstates performance |
| Features | Drop sensors >50% missing, constant, or near-duplicate (\|r\| > 0.95); median impute + missing-value flags; scale | Fitted inside each training fold, so the test lots never influence preprocessing |
| Models | No-model baseline, L1 logistic regression, random forest, gradient boosting | From simple and explainable to flexible; picked by CV PR-AUC |
| Metric | PR-AUC, plus **failures caught when inspecting the riskiest 10% of lots** | With 7% failures, accuracy is meaningless; capacity-limited recall is what a quality lead can act on |
| Decision | Inspect the riskiest q% of lots, with q chosen on development lots to minimise cost (a missed failure = N inspections) | Turns a score into a policy; the report shows how q moves with N |
| Explain | Permutation importance on the test lots, scored by PR-AUC | Model-agnostic and measured on unseen lots |
| Monitor | I-MR control charts for the top sensors, limits from early passing lots, Nelson rules 1 and 2 | Hands quality a tool they already use, and measures failure-rate lift when a chart signals |

## Outputs

```
results/model_comparison.csv   CV PR-AUC / ROC-AUC / capacity recall per model (mean and sd)
results/test_metrics.json      held-out performance, confusion matrix, cost vs baselines
results/cost_sensitivity.csv   inspection policy and cost at five cost ratios
results/sensor_importance.csv  permutation importance on test lots
results/spc_summary.csv        control-chart limits and failure-rate lift per sensor
docs/findings.md               write-up with tables
docs/figures/                  PR curve, cost curve, importance, weekly failure rate, control charts
tableau/                       dashboard guide (make tableau copies the CSVs)
```

## Run it

```bash
make setup && source .venv/bin/activate
make all      # download, train, monitor, report, tableau
make test     # synthetic fixture, about 20 seconds
```

## Data

McCann, M. & Johnston, A. (2008). *SECOM* [Dataset]. UCI Machine Learning Repository.
[doi.org/10.24432/C54305](https://doi.org/10.24432/C54305). 1,567 lots, 590 anonymised sensors, pass/fail label and
timestamp per lot. `tests/fixtures/secom_sample` is **synthetic**, in the same file format, and only for tests.

## Limits

- Sensors are anonymised, so the analysis can say which signals matter but not what they physically measure.
- SECOM has 104 failing lots in total, so the test period holds only about 20; fold-to-fold spread in CV is reported alongside the means.
- The cost of a missed failure is an assumption; the decision is shown at five values rather than one.
