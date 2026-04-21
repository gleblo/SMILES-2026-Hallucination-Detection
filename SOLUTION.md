# Solution

## Reproducibility

Used environment: Python 3.14 on Apple Silicon with MPS.

Run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --no-user -r requirements.txt
python solution.py
```

This produces `results.json` and `predictions.csv`.

In my final run the mean test AUROC was `0.7415769518980169`, the mean test accuracy was `0.7198561303289961`, and the mean test F1 was `0.830350799098737`.

## Final approach

I changed only `aggregation.py`, `probe.py`, and `splitting.py`.

For aggregation I did not use only the last token from the final layer. Instead I combined several views of the hidden states: the last token from layers `-1`, `-2`, and `-4`, mean pooled representations over the last part of the sequence for the same layers, and a few summary statistics from the final layer. This gave a much richer representation of the answer than the baseline.

For the classifier I used a scaled logistic regression with class balancing and validation based threshold tuning. I tried more complicated models, but on this dataset they tended to fit the training split too well and were less stable on validation and test folds.

For evaluation I used stratified 5 fold splitting. Inside each fold the non test part is split again into train and validation with stratification. This gave a more stable estimate than relying on one split.

## Notes on experiments

The main discarded variants were a small neural probe, PCA based versions of the linear model, and blends with tree models. They were not included because they did not beat the final setup on the main metric.
