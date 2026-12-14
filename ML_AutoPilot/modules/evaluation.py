"""Step 8: compare models, inspect the best one and download everything."""
import json
from io import BytesIO

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn import metrics as mt

from modules import prediction
from modules.model_selection import table
from modules.report_generation import pdf_report
from utils.session_manager import current_data
from utils.visualizations import show


def render():
    split, results = st.session_state.split, st.session_state.results
    st.session_state.done.add(7)
    st.subheader("Results and download")
    comparison = table(results)
    classify = split["problem"] == "Classification"
    names = [c for c in comparison.columns[3:-1]]
    metric = st.selectbox("Choose the best model by", names, index=names.index("F1") if classify else 0)
    values = comparison[metric]
    best = comparison.loc[values.idxmin() if metric in ("MAE", "MSE", "RMSE") else values.idxmax(), "Model"]
    result = results[best]
    pipe = result["pipe"]
    st.success(f"Best model: {best} ({metric} {result['metrics'][metric]:.4f}, {result['status']})")
    st.write("Parameters:", result["params"] or "defaults")
    st.dataframe(comparison, hide_index=True, width="stretch")
    show(px.bar(comparison, x="Model", y=metric))

    y, pred = split["y_test"], pipe.predict(split["X_test"])
    if classify:
        labels = pipe.classes_
        show(px.imshow(mt.confusion_matrix(y, pred, labels=labels), text_auto=True,
                       x=[str(v) for v in labels], y=[str(v) for v in labels],
                       labels={"x": "Predicted", "y": "Actual"}, title="Confusion matrix"))
        st.code(mt.classification_report(y, pred, zero_division=0))
        if "ROC-AUC" in result["metrics"]:
            s = (pipe.predict_proba(split["X_test"])[:, 1] if hasattr(pipe, "predict_proba")
                 else pipe.decision_function(split["X_test"]))
            fpr, tpr, _ = mt.roc_curve(y == labels[1], s)
            show(px.line(x=fpr, y=tpr, title="ROC curve",
                         labels={"x": "False positive rate", "y": "True positive rate"}))
    else:
        show(px.scatter(x=y, y=pred, labels={"x": "Actual", "y": "Predicted"}, title="Actual vs predicted"))
        show(px.scatter(x=pred, y=y - pred, labels={"x": "Predicted", "y": "Residual"}, title="Residuals"))

    st.subheader("Downloads")
    data = current_data()
    features = pipe.named_steps["prep"]
    X_all = pd.concat([split["X_train"], split["X_test"]]).sort_index()
    processed = pd.DataFrame(features.transform(X_all), columns=features.get_feature_names_out())
    processed[split["target"]] = data.loc[X_all.index, split["target"]].values
    model = BytesIO()
    joblib.dump(pipe, model)
    files = [("Cleaned data", data.to_csv(index=False), "cleaned_data.csv"),
             ("Processed data", processed.to_csv(index=False), "processed_data.csv"),
             ("Model comparison", comparison.to_csv(index=False), "model_comparison.csv"),
             ("Evaluation metrics", pd.DataFrame([result["metrics"]]).to_csv(index=False), "metrics.csv"),
             ("Best model", model.getvalue(), "best_model.joblib"),
             ("Best parameters", json.dumps(result["params"] or pipe.named_steps["model"].get_params(),
                                            default=str, indent=2), "best_parameters.json"),
             ("PDF report", pdf_report(st.session_state.name, split, best, result, comparison), "report.pdf")]
    for i, (label, content, filename) in enumerate(files):
        if i % 4 == 0:
            columns = st.columns(4)
        columns[i % 4].download_button(label, content, filename, width="stretch")
    prediction.render(pipe)
