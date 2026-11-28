# Income classification on the UCI Adult dataset

Can a model tell whether a person's annual income is above $50K, and **how much does it add over simply
guessing the majority class?** This repo answers that on the UCI Adult dataset (48,842 rows, 14 features,
23.9% above $50K), with honest baselines, imbalance handling and explainability.

> **Scope.** This is *income classification* on a 1994 US census extract, not salary prediction. The dollar
> threshold is from 1994 and the results should not be applied to today's salaries.

![Left: precision-recall curves on the held-out test set. Right: top 8 features by permutation importance.](results/income_report.png)

## Results (held-out 20% test set, one stratified split, seed 42)

| Model | Accuracy | Precision (>50K) | Recall (>50K) | F1 (>50K) | ROC-AUC |
|---|---|---|---|---|---|
| Majority baseline (always "<=50K") | 0.761 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic regression | 0.854 | 0.743 | 0.599 | 0.663 | 0.906 |
| Random forest | 0.858 | 0.739 | 0.630 | 0.680 | 0.906 |
| Random forest, balanced classes | 0.848 | 0.660 | 0.752 | 0.703 | 0.906 |
| Random forest, threshold 0.37 (tuned on training data) | 0.850 | 0.668 | 0.743 | 0.704 | 0.906 |

Full numbers: [`results/income_metrics.csv`](results/income_metrics.csv).

## Findings
1. **The model adds about 10 accuracy points over the baseline** (76.1% to 85.8%). Accuracy alone is misleading here,
   because three quarters of the rows are "<=50K"; the baseline already scores 76%, so precision and recall for the
   >50K class are reported too.
2. **A plain logistic regression matches the random forest.** ROC-AUC is 0.906 for both, and the accuracy gap
   (85.4% vs 85.8%) is smaller than the sampling noise of a ~9,770-row test set (about ±0.4 points). I do not claim the forest is better.
3. **Handling class imbalance trades precision for recall; it does not improve ranking.** `class_weight="balanced"`
   raises recall from 63.0% to 75.2% and lowers precision from 73.9% to 66.0%, with ROC-AUC unchanged. Choosing the
   decision threshold on the training data only (out-of-fold) lands at almost the same point (recall 74.3%, precision 66.8%).
   Which is better depends on whether missing a high earner or flagging a wrong one costs more.
4. **Most influential features** (drop in test ROC-AUC when shuffled): marital status (0.040), capital gain (0.039),
   age (0.027), occupation (0.016), hours per week (0.016). Education looks small (0.007) because `education` and
   `education-num` carry the same information, so permutation importance splits the credit between them.
   These are associations in the model, not causes.

## Limitations
- One train/test split and no confidence intervals; differences of a few tenths of a point are within noise.
- 1994 data and 1994 dollars.
- No hyperparameter tuning; default-style models only.
- The data includes `fnlwgt` (a census sampling weight, not a personal attribute) and sensitive attributes
  (`sex`, `race`, `native-country`). No fairness audit was done, so do not use this model to make decisions about people.
- Permutation importance is computed for the balanced random forest only, and is distorted by correlated features.

## Reproduce
```
pip install -r requirements.txt
python src/income_classification.py
```
The script downloads the data from OpenML, so nothing needs to be fetched by hand. It writes
`results/income_metrics.csv`, `results/income_importance.csv` and `results/income_report.png`.
Dataset: [UCI Adult](https://archive.ics.uci.edu/dataset/2/adult) (Becker & Kohavi, 1996).

## Files
- `src/income_classification.py`: the whole pipeline (split, models, metrics, importance, figure)
- `results/`: output tables and figure