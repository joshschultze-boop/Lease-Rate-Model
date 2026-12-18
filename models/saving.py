"""Saving a fitted model for the prediction site (the Predictions page, section 6).

The prediction site doesn't fit models: it loads a model you fitted here and saved. This file does the saving.

HOW THE FIT IS KEPT (no model file needs changing)
  The Predictions page wraps its run_model() call in keep_fit(). While it's active, Python's trace hook
  remembers the local variables that run_model() and the model's fit_and_predict() had when they finished
  (only those two functions are watched). From them, saving takes:
    - the fitted DataFramePreprocessor (run_model's `preprocessor`)
    - the fitted model: the local variable of fit_and_predict whose .predict() gives exactly the predictions
      fit_and_predict returned (for most model files, the variable called `model`), and how the prepared rows
      are handed to it (as they are, or with blanks filled and as an array, for a Keras network;
      INPUT_CONVERSIONS in models/saved_model.py)

  A model file that does more than that (e.g. it trains on log rent and converts back) says what to keep and
  how to predict, and is then saved the same way:
      SAVED_VARIABLES = ["model", "y_scaler"]          # local variables of fit_and_predict to keep
      def predict_saved(saved, X):                     # saved: {name: value}; X: prepared rows, like X_test
          return saved["y_scaler"].inverse_transform(saved["model"].predict(X).reshape(-1, 1)).ravel()

THE CHECK (when you click "Check and prepare the file")
  1. The model is fitted once more with the same seed, on the same training rows, predicting the test rows plus
     "probe" rows: copies of a test row with one number or date predictor left blank. If that refit predicts the
     test rows exactly as before, its probe predictions show how the model file handles blanks.
  2. The fitted model (and how to hand it the rows) must reproduce fit_and_predict's predictions on the test rows,
     and on the probe rows when step 1 could check them.
  3. The file is written, read back, and must predict every test row (and probe row) exactly the same, through
     models/saved_model.py: the same code the site uses.

WHAT A SAVED MODEL FILE HOLDS (one dictionary; models/saved_model.py reads it)
  format, format_version       "lease-rent-model", 1
  name, saved_at               the name shown on the site, and when it was saved
  model_name, model_file, description, parameters, seed, min_frequency
  numerical, dates, categorical, target                   the columns chosen in section 2
  preprocessor, fitted, input, predict_saved              what predicts (see above)
  recipe                       cleaning and preprocessing steps and settings to run on a new property
  row_checks                   the training data's state list and Lease BCR limit (the site flags properties outside them)
  training_rows, training_ranges   how many rows it was fitted on, and each number/date predictor's min and max
  test_errors                  RMSE and proportional error on the test data (only if you choose to include them)
  blanks_checked               whether step 1 could check blank values
  versions, needs              package versions it was saved with, and the modules needed to load it
  It holds no rows of your training or test data, and no file names.
"""

import pickle
import pickletools
import platform
import sys
from contextlib import contextmanager
from datetime import datetime
from importlib import metadata
from types import BuiltinFunctionType, FunctionType, MethodType, ModuleType

import numpy as np
import pandas as pd
import streamlit as st

import cleaning.steps as cleaning_steps
import preprocessing.steps as preprocessing_steps
from models import saved_model
from models.shared import run_model


# ---------------------------------------------------------------------
# Keeping the fit (called by the Predictions page around run_model)
# ---------------------------------------------------------------------

@contextmanager
def keep_fit(model):
    """
    While active, remember the local variables of run_model() and of model.fit_and_predict() as they finish.
    Yields a dictionary that fills in as they finish: {"run_model": {...}, "fit_and_predict": {...}}.
    """
    watched = {run_model.__code__: "run_model", model.fit_and_predict.__code__: "fit_and_predict"}
    kept = {}

    def watch_frame(frame, event, arg):
        if event == "return":
            kept[watched[frame.f_code]] = dict(frame.f_locals)
        return watch_frame

    def watch_calls(frame, event, arg):
        if frame.f_code in watched:
            frame.f_trace_lines = False   # only the "return" event is needed
            return watch_frame
        return None

    previous = sys.gettrace()
    sys.settrace(watch_calls)
    try:
        yield kept
    finally:
        sys.settrace(previous)


def saveable_fit(kept, model, choices, seed, fit):
    """
    What section 6 needs to save this run (kept in st.session_state with the results, never in the saved file
    except where _build_and_check says). {"problem": message} if it can't be saved. Never raises, so a problem
    here can't stop the results showing.
    """
    try:
        run_locals, fit_locals = kept.get("run_model"), kept.get("fit_and_predict")
        if not run_locals or not fit_locals:
            return {"problem": "The fit couldn't be kept for saving (another tool may be using Python's trace hook). "
                               "Fit the model again."}
        predictors = run_locals["predictors"]   # run_model's own function for the predictor columns
        training = predictors(run_locals["training"][run_locals["has_target"]])
        ranges = {}
        for column in choices["numerical"] + choices["dates"]:
            values = pd.to_numeric(training[column], errors="coerce")
            if values.notna().any():
                ranges[column] = (float(values.min()), float(values.max()))
        return {
            "problem": None,
            "model": model,
            "preprocessor": run_locals["preprocessor"],
            "fit_locals": fit_locals,
            "X_train": run_locals["X_train"], "y_train": run_locals["y_train"], "X_test": run_locals["X_test"],
            "test_table": run_locals["test"],
            "predictions": np.asarray(fit["predictions"], dtype=float),
            "model_file": model.__name__,
            "model_name": model.NAME,
            "description": model.DESCRIPTION,
            "parameters": dict(choices["parameters"]),
            "seed": int(seed),
            "min_frequency": choices["min_frequency"],
            "numerical": list(choices["numerical"]),
            "dates": list(choices["dates"]),
            "categorical": list(choices["categorical"]),
            "target": choices["target"],
            "training_rows": fit["training_rows"],
            "training_ranges": ranges,
        }
    except Exception as error:
        return {"problem": f"This fit can't be saved: {error}"}


# ---------------------------------------------------------------------
# Finding the fitted model and checking it
# ---------------------------------------------------------------------

def _as_predictions(values):
    return np.asarray(values, dtype=float).reshape(-1)


def _same(a, b):
    return a.shape == b.shape and np.allclose(a, b, rtol=1e-7, atol=1e-6, equal_nan=True)


def _probe_rows(saving):
    """Copies of the first test row, each with one number or date predictor blank, then one with all of them blank."""
    columns = saving["numerical"] + saving["dates"]
    base = saving["test_table"].iloc[[0]]
    probes = []
    for blank in [[column] for column in columns] + [columns]:
        row = base.copy()
        row[blank] = None
        probes.append(row)
    return pd.concat(probes, ignore_index=True)


def _expected_predictions(saving):
    """
    Refit with the same seed on the test rows plus probe rows. Returns (probe table, the model file's own predictions
    for the probe rows), or (probe table, None) if the refit doesn't repeat the original predictions.
    """
    model, preprocessor = saving["model"], saving["preprocessor"]
    probes = _probe_rows(saving)
    X_probes = preprocessor.transform(saved_model.predictor_columns(saving, probes))
    X_both = pd.concat([saving["X_test"], X_probes], ignore_index=True)
    result = model.fit_and_predict(saving["X_train"], saving["y_train"], X_both, random_state=saving["seed"],
                                   **saving["parameters"])
    predictions = _as_predictions(result[0] if isinstance(result, tuple) else result)
    count = len(saving["X_test"])
    if not _same(predictions[:count], saving["predictions"]):
        return probes, None
    return probes, predictions[count:]


def _file(model):
    return f"models/{model.__name__.split('.')[-1]}.py"


def _find_fitted(saving, probes, probe_predictions):
    """
    (fitted, input conversion, predict_saved or None) that reproduces fit_and_predict on the test rows, and on the
    probe rows when their predictions are known. A message saying why, if nothing does.
    """
    model, fit_locals = saving["model"], saving["fit_locals"]
    X_test = saving["X_test"]
    X_probes = saving["preprocessor"].transform(saved_model.predictor_columns(saving, probes))

    def reproduces(predict):
        try:
            if not _same(_as_predictions(predict(X_test.copy())), saving["predictions"]):
                return False
            return probe_predictions is None or _same(_as_predictions(predict(X_probes.copy())), probe_predictions)
        except Exception:
            return False

    # The model file says what to keep and how to predict.
    if hasattr(model, "SAVED_VARIABLES") and hasattr(model, "predict_saved"):
        missing = [name for name in model.SAVED_VARIABLES if name not in fit_locals]
        if missing:
            return f"SAVED_VARIABLES in {_file(model)} names variables fit_and_predict doesn't have: {', '.join(missing)}."
        saved = {name: fit_locals[name] for name in model.SAVED_VARIABLES}
        if reproduces(lambda X: model.predict_saved(saved, X)):
            return saved, "as prepared", model.predict_saved
        return (f"predict_saved in {_file(model)} doesn't give the same predictions as fit_and_predict"
                + (" (on the test rows, or on rows with blank values)" if probe_predictions is not None else "")
                + ", so this model can't be saved.")

    # Otherwise, a local variable with .predict() that reproduces the predictions with one of the input conversions.
    skip = {"X_train", "y_train", "X_test", "random_state", *model.PARAMETERS}
    not_models = (type, ModuleType, FunctionType, BuiltinFunctionType, MethodType)
    candidates = [name for name, value in fit_locals.items()
                  if name not in skip and not isinstance(value, not_models) and callable(getattr(value, "predict", None))]
    for name in candidates:
        fitted = fit_locals[name]
        for conversion_name, convert in saved_model.INPUT_CONVERSIONS.items():
            if reproduces(lambda X: fitted.predict(convert(X))):
                return fitted, conversion_name, None

    return (f"{model.NAME} can't be saved automatically. "
            + (f"Its file's {', '.join(candidates)} didn't reproduce fit_and_predict's predictions"
               if candidates else "Nothing in fit_and_predict has a .predict() method")
            + (", including on rows with blank values" if probe_predictions is not None else "")
            + f". This happens when {_file(model)} does more around predicting (for example, converting log "
            "rent back to dollars or scaling the target). To save it, add SAVED_VARIABLES and predict_saved to "
            "the model file (see the top of models/saving.py).")


# ---------------------------------------------------------------------
# Section 6 on the Predictions page
# ---------------------------------------------------------------------

def show_save_section(result):
    """Section 6: choose how a new property is prepared, then check the saved file and download it."""
    if result is None:
        return
    st.header("6. Save this model for the prediction site")
    st.write("Saves the fitted model above as a file for the prediction site. The file holds the fitted model and "
             "the steps for preparing a new property. It holds none of your rows and no file names.")
    saving = result.get("saving")
    if saving is None:
        st.info("Fit the model again to save it.")
        return
    if saving["problem"]:
        st.warning(saving["problem"])
        return

    recipe, row_checks = _choose_recipe()
    missing = _predictors_not_made(saving, recipe)
    if missing:
        st.error("The model uses these columns, but the preprocessing steps above don't make them: "
                 + ", ".join(missing) + ". Choose the steps your training data used.")

    name = st.text_input("Name shown on the site", value=result["model_name"]).strip()
    include_errors = False
    if result["metrics"] is not None:
        include_errors = st.checkbox(
            "Show this model's test errors (RMSE and proportional error) on the site", value=False,
            help="Off: the site shows only the model, its settings, and how many rows it was trained on.")

    file_key = repr((result["run_id"], name, recipe, row_checks, include_errors))
    if st.button("Check and prepare the file", type="primary", disabled=bool(missing) or not name,
                 help="Fits the model once more with the same seed to check how it handles blank values, then "
                      "saves the file, reads it back, and checks its predictions."):
        with st.spinner("Checking the model, saving it, and reading it back..."):
            try:
                prepared = _build_and_check(saving, result, name, recipe, row_checks, include_errors)
            except Exception as error:
                st.error(f"The model couldn't be saved: {error}")
            else:
                st.session_state["saved_model_file"] = {"key": file_key, **prepared}

    prepared = st.session_state.get("saved_model_file")
    if not prepared or prepared["key"] != file_key:
        return
    st.success(f"Checked: read back from the file, the model predicts all {prepared['checked_rows']} test rows exactly "
               "as above" + (f", and {prepared['probe_rows']} rows with blank values exactly as the model file does."
                             if prepared["blanks_checked"] else "."))
    if not prepared["blanks_checked"]:
        st.warning("Fitting this model again with the same seed gave different predictions, so how it handles blank "
                   "values couldn't be double-checked. On the site, try a property with some optional fields left blank "
                   "and compare with this page.")
    if prepared["input"] != "as prepared":
        st.caption(f"Rows are handed to this model {prepared['input']}, as its model file does.")
    st.download_button("Download the model file", data=prepared["bytes"], file_name=prepared["file_name"],
                       mime="application/octet-stream", type="primary")
    st.write("**Put it in the prediction site's `saved_models` folder.** For the site to prepare and predict exactly as "
             "here, its requirements.txt needs these versions:")
    st.code("\n".join(prepared["requirements"]), language="text")
    st.caption(f"Saved with Python {platform.python_version()}. Choose the same Python version for the site.")
    if prepared["model_files"]:
        st.warning("Also copy these files from this app's models folder into the site's models folder: "
                   + ", ".join(f"models/{module.split('.')[-1]}.py" for module in prepared["model_files"]))


def _choose_recipe():
    """
    The cleaning and preprocessing steps and settings for a new property, starting from your Test Data run
    (the steps that made the test data), else your Clean Data and Preprocess runs, else the defaults.
    Also the training data's row filters, which the site uses to flag a property outside them.
    """
    test_recipe = (st.session_state.get("test_data_run") or {}).get("recipe")
    cleaning_result, preprocess_result = st.session_state.get("cleaning_result"), st.session_state.get("preprocess_result")
    if test_recipe:
        cleaning_start = {"steps": test_recipe["cleaning_steps"], "settings": test_recipe["cleaning_settings"]}
        preprocessing_start = {"steps": test_recipe["preprocessing_steps"], "settings": test_recipe["preprocessing_settings"]}
        source = "Starting from the steps your Test Data run used in this session."
    else:
        cleaning_start, preprocessing_start = cleaning_result, preprocess_result
        source = ("Starting from your Clean Data and Preprocess runs in this session." if cleaning_result or preprocess_result
                  else "No Test Data, Clean Data or Preprocess run in this session, so these are the defaults. "
                       "Make them match the steps your training data used, including the start date for dates.")

    st.subheader("How the site prepares a property")
    st.caption(source + " The site runs these on each property it's given, like the Test Data page does.")
    with st.expander("Cleaning steps and settings"):
        cleaning_choices, cleaning_settings = cleaning_steps.choose_steps(start=cleaning_start)
    with st.expander("Preprocessing steps and settings"):
        preprocessing_choices, preprocessing_settings = preprocessing_steps.choose_steps(
            has_rent=False, start=preprocessing_start)
    st.caption(f"Dates count days from **{preprocessing_settings['start_date']:%Y-%m-%d}**. "
               "This must be the start date your training data used.")

    training_settings = (preprocess_result or {}).get("settings", {})
    left, right = st.columns(2)
    states = left.multiselect("States in your training data (the site flags a property elsewhere)",
                              preprocessing_steps.ALL_STATES, default=training_settings.get("states_to_keep", ["CO"]))
    bcr = right.number_input("Lease BCR limit of your training data (the site flags a property above it)",
                             min_value=0.0, step=0.05, value=float(training_settings.get("lease_bcr_maximum", 0.25)))
    recipe = {"cleaning_steps": cleaning_choices, "cleaning_settings": cleaning_settings,
              "preprocessing_steps": preprocessing_choices, "preprocessing_settings": preprocessing_settings}
    return recipe, {"states_to_keep": states, "lease_bcr_maximum": bcr}


def _predictors_not_made(saving, recipe):
    """Predictors the preprocessing steps wouldn't make, found by running them on a made-up row."""
    example = {column: "X" for column in preprocessing_steps.CATEGORICAL_COLUMNS}
    example.update({column: 1.0 for column in preprocessing_steps.NUMERICAL_COLUMNS})
    example.update({column: "2020-01-01" for column in preprocessing_steps.DATE_COLUMNS})
    output, _ = preprocessing_steps.run_steps(pd.DataFrame([example]), recipe["preprocessing_steps"],
                                              recipe["preprocessing_settings"], has_rent=False)
    predictors = saving["numerical"] + saving["dates"] + saving["categorical"]
    return [column for column in predictors if column not in output.columns]


def _build_and_check(saving, result, name, recipe, row_checks, include_errors):
    probes, probe_predictions = _expected_predictions(saving)
    found = _find_fitted(saving, probes, probe_predictions)
    if isinstance(found, str):
        raise ValueError(found)
    fitted, conversion, predict_saved = found

    bundle = {
        "format": saved_model.FORMAT,
        "format_version": saved_model.FORMAT_VERSION,
        "name": name,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        **{key: saving[key] for key in [
            "model_name", "model_file", "description", "parameters", "seed", "min_frequency", "numerical", "dates",
            "categorical", "target", "preprocessor", "training_rows", "training_ranges"]},
        "fitted": fitted,
        "input": conversion,
        "predict_saved": predict_saved,
        "recipe": recipe,
        "row_checks": row_checks,
        "test_errors": result["metrics"] if include_errors else None,
        "blanks_checked": probe_predictions is not None,
    }
    modules = _modules_needed(bundle)
    bundle["needs"] = modules
    bundle["versions"] = {"python": platform.python_version(), **_package_versions(modules)}

    data = saved_model.to_bytes(bundle)
    loaded = saved_model.from_bytes(data)
    checks = [(saving["test_table"], saving["predictions"])]
    if probe_predictions is not None:
        checks.append((probes, probe_predictions))
    for table, expected in checks:
        again = saved_model.predict(loaded, table)
        if not _same(again, expected):
            largest = float(np.nanmax(np.abs(again - expected)))
            raise ValueError(f"read back from the file, it predicts differently (largest difference {largest:,.4f}).")

    file_name = " ".join("".join(ch if ch.isalnum() or ch in "._-" else " " for ch in name).split()) + saved_model.FILE_EXTENSION
    return {
        "bytes": data,
        "file_name": file_name,
        "checked_rows": len(saving["predictions"]),
        "probe_rows": len(probes),
        "blanks_checked": probe_predictions is not None,
        "input": conversion,
        "requirements": [f"{package}=={version}" for package, version in bundle["versions"].items() if package != "python"],
        "model_files": [module for module in modules if module.startswith("models.")
                        and module not in ("models.shared", "models.saved_model")],
    }


def _modules_needed(bundle):
    """The modules the saved file refers to (what the site must be able to import to read it)."""
    try:
        data = pickle.dumps(bundle, protocol=2)   # protocol 2 names every class it refers to as "module name"
    except Exception:
        objects = [bundle["preprocessor"], bundle["fitted"], bundle["predict_saved"]]
        return sorted({type(item).__module__ for item in objects if item is not None})
    modules = set()
    for opcode, argument, _ in pickletools.genops(data):
        if opcode.name == "GLOBAL":
            modules.add(argument.split(" ")[0])
    return sorted(modules)


# Always listed, because cleaning and preprocessing a property depends on them too.
PROCESSING_PACKAGES = ["numpy", "pandas", "scikit-learn", "openpyxl", "geopandas", "shapely", "pyproj", "geopy"]


def _package_versions(modules):
    """
    {pip package: version}: PROCESSING_PACKAGES, plus the third-party packages behind these modules
    (scikit-learn, lightgbm, ...). Pinning these on the site makes it prepare and predict exactly as here.
    """
    distributions = metadata.packages_distributions()
    versions = {}
    for package in PROCESSING_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    for module in modules:
        top = module.split(".")[0]
        if top in sys.stdlib_module_names or top in ("builtins", "__builtin__", "copy_reg", "models"):
            continue
        for package in distributions.get(top, []):
            versions[package] = metadata.version(package)
    return dict(sorted(versions.items()))
