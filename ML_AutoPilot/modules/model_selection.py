"""Step 6: train and score several algorithms."""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn import ensemble as en, linear_model as lm, metrics as mt
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from modules.preprocessing import build

MODELS = {
    "Classification": {
        "Logistic Regression": lm.LogisticRegression(max_iter=2000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": en.RandomForestClassifier(random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(),
        "Support Vector Machine": SVC(),
        "Gradient Boosting": en.GradientBoostingClassifier(random_state=42),
        "Naive Bayes": GaussianNB(),
        "Extra Trees": en.ExtraTreesClassifier(random_state=42)},
    "Regression": {
        "Linear Regression": lm.LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": en.RandomForestRegressor(random_state=42),
        "K-Nearest Neighbors": KNeighborsRegressor(),
        "Support Vector Regressor": SVR(),
        "Gradient Boosting": en.GradientBoostingRegressor(random_state=42),
        "Ridge": lm.Ridge(), "Lasso": lm.Lasso(alpha=0.1),
        "Extra Trees": en.ExtraTreesRegressor(random_state=42)}}


def score(pipe, split):
    X, y = split["X_test"], split["y_test"]
    pred = pipe.predict(X)
    if split["problem"] == "Regression":
        mse = mt.mean_squared_error(y, pred)
        return {"R2": mt.r2_score(y, pred), "MAE": mt.mean_absolute_error(y, pred),
                "MSE": mse, "RMSE": np.sqrt(mse)}
    p, r, f, _ = mt.precision_recall_fscore_support(y, pred, average="weighted", zero_division=0)
    result = {"Accuracy": mt.accuracy_score(y, pred), "Precision": p, "Recall": r, "F1": f}
    if len(pipe.classes_) == 2 and y.nunique() == 2:
        values = (pipe.predict_proba(X)[:, 1] if hasattr(pipe, "predict_proba")
                  else pipe.decision_function(X))
        result["ROC-AUC"] = mt.roc_auc_score(y == pipe.classes_[1], values)
    return result


def entry(pipe, split, params, status):
    return {"pipe": pipe, "params": params, "status": status, "metrics": score(pipe, split),
            "train": pipe.score(split["X_train"], split["y_train"])}


def table(results):
    return pd.DataFrame([{"Model": name, "Training score": r["train"],
                          "Testing score": r["pipe"].score(st.session_state.split["X_test"],
                                                           st.session_state.split["y_test"]),
                          **r["metrics"], "Optimization": r["status"]}
                         for name, r in results.items()])


def render():
    split = st.session_state.split
    st.subheader(f"Model selection: {split['problem'].lower()}")
    models = MODELS[split["problem"]]
    chosen = st.multiselect("Models to train", list(models), default=list(models))
    if st.button("Train models", type="primary", disabled=not chosen):
        bar, results = st.progress(0.0), {}
        for i, name in enumerate(chosen):
            bar.progress(i / len(chosen), text=f"Training {name}")
            pipe = Pipeline([("prep", build(split["X_train"], *st.session_state.prep)),
                             ("model", models[name])])
            try:
                pipe.fit(split["X_train"], split["y_train"])
                results[name] = entry(pipe, split, {}, "Default")
            except Exception as error:
                st.warning(f"{name} failed: {error}")
        st.session_state.results = results
        if results:
            st.session_state.done.add(5)
            st.rerun()
    if st.session_state.results:
        st.success(f"{len(st.session_state.results)} models trained")
        st.dataframe(table(st.session_state.results), hide_index=True, width="stretch")
