"""Step 7: tune one model with cross-validation on the training data only."""
import json

import streamlit as st
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from modules.model_selection import entry, table

TREE = {"max_depth": [None, 5, 10], "min_samples_split": [2, 10], "min_samples_leaf": [1, 4]}
FOREST = {"n_estimators": [100, 200], "max_features": ["sqrt", 1.0], **TREE}
GRIDS = {
    "Logistic Regression": {"C": [0.1, 1, 10]},
    "Decision Tree": TREE, "Random Forest": FOREST, "Extra Trees": FOREST,
    "K-Nearest Neighbors": {"n_neighbors": [3, 5, 7, 11], "weights": ["uniform", "distance"], "p": [1, 2]},
    "Support Vector Machine": {"C": [0.1, 1, 10], "kernel": ["rbf", "linear"]},
    "Support Vector Regressor": {"C": [0.1, 1, 10, 100], "kernel": ["rbf", "linear"]},
    "Gradient Boosting": {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1],
                          "max_depth": [2, 3], "subsample": [0.8, 1.0]},
    "Naive Bayes": {"var_smoothing": [1e-9, 1e-7, 1e-5]},
    "Linear Regression": {"fit_intercept": [True, False]},
    "Ridge": {"alpha": [0.1, 1, 10]}, "Lasso": {"alpha": [0.01, 0.1, 1]}}
SCORING = {"Classification": {"F1": "f1_weighted", "Accuracy": "accuracy",
                              "Precision": "precision_weighted", "Recall": "recall_weighted",
                              "ROC-AUC": "roc_auc"},
           "Regression": {"R2": "r2", "RMSE": "neg_root_mean_squared_error",
                          "MSE": "neg_mean_squared_error", "MAE": "neg_mean_absolute_error"}}


def render():
    split, results = st.session_state.split, st.session_state.results
    st.subheader("Model optimization")
    st.caption("Optional. Press Next to skip to the results.")
    name = st.selectbox("Model", [n for n in results if n in GRIDS])
    method = st.radio("Technique", ["RandomizedSearchCV", "GridSearchCV"], horizontal=True)
    folds = st.slider("Cross-validation folds", 2, 10, 5)
    scoring = dict(SCORING[split["problem"]])
    if split["y_train"].nunique() != 2:
        scoring.pop("ROC-AUC", None)
    metric = st.selectbox("Scoring metric", list(scoring))
    text = st.text_area("Search space (JSON, editable)", json.dumps(GRIDS[name]), key=f"grid_{name}")
    if st.button("Optimize", type="primary"):
        try:
            grid = {f"model__{k}": v for k, v in json.loads(text).items()}
            options = dict(cv=folds, scoring=scoring[metric], n_jobs=-1, error_score="raise")
            base = clone(results[name]["pipe"])
            search = (GridSearchCV(base, grid, **options) if method == "GridSearchCV" else
                      RandomizedSearchCV(base, grid, n_iter=10, random_state=split["seed"], **options))
            with st.spinner("Searching..."):
                search.fit(split["X_train"], split["y_train"])
            params = {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
            item = entry(search.best_estimator_, split, params, "Optimized")
            item["cv"] = (metric, abs(search.best_score_))
            results[f"{name} (optimized)"] = item
            st.session_state.done.add(6)
            st.rerun()
        except Exception as error:
            st.error(f"Optimization failed: {error}")
    tuned = results.get(f"{name} (optimized)")
    if tuned:
        st.success(f"Best CV {tuned['cv'][0]}: {tuned['cv'][1]:.4f}")
        st.json(tuned["params"])
        st.write("Before and after")
        st.dataframe(table({n: results[n] for n in (name, f"{name} (optimized)")}),
                     hide_index=True, width="stretch")
