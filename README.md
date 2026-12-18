# Changes to the main Lease Comps app

These add **section 6, "Save this model for the prediction site"**, to the Predictions page. Copy the files into
your repository at the same paths.

| File | Change |
|---|---|
| `models/saving.py` | **New.** Keeps the fitted model from a Predictions page run, checks it, and writes the model file. |
| `models/saved_model.py` | **New.** Reads a model file and predicts with it. The prediction site uses this same file. |
| `pages/4_Predictions.py` | **4 small edits:** imports `saving`, wraps the `run_model(...)` call in `with saving.keep_fit(model) as kept:`, adds `"saving": ...` to the stored results, and shows section 6 at the bottom. |
| `pages/3_Test_Data.py` | **1 small edit:** remembers the cleaning and preprocessing steps of the last run (`"recipe"` in `test_data_run`), so section 6 starts from them. |

**Your 13 model files don't need changes.** Section 6 finds the fitted model inside `fit_and_predict` by itself. It
then fits the model once more with the same seed to check how it handles blank values. Before offering the
download, it makes sure the saved file reproduces the page's predictions exactly.

If a model file does more than call `.predict()` (for example, it trains on a scaled or log target and converts
back), section 6 says it can't be saved automatically. The fix is two additions to that model file, explained
at the top of `models/saving.py`. Here is an example for a network trained on a standardized target:

```python
SAVED_VARIABLES = ["model", "mean", "std"]          # local variables of fit_and_predict to keep

def predict_saved(saved, X):                         # X: the prepared rows, like X_test
    return saved["model"].predict(X.fillna(0).to_numpy("float32"), verbose=0).ravel() * saved["std"] + saved["mean"]
```

No new packages are needed: `joblib` comes with scikit-learn.
