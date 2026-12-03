# Breast cancer classification

Three classifiers on the UCI breast cancer dataset: logistic regression, a shallow random
forest and Gaussian naive Bayes. The 70/30 split is stratified and fixed at seed 42, so every
model is scored on the same 171 held-out samples.

The metrics that matter are on the page: malignant recall, malignant precision and ROC AUC.
Overall accuracy is reported too, but a model that calls every mass benign would score about
63% and be useless.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Stack

- Python 3.12, Streamlit 1.68, scikit-learn 1.7.2
- Heroku stack `heroku-26`, builder `heroku/builder:26`
- Models are trained at startup with `@st.cache_resource`; there is no pickle to drift out of
  sync with the scikit-learn version.

## What changed in the 2026 rebuild

- Removed `st.set_option('deprecation.showPyplotGlobalUse', ...)`, which no longer exists.
- ROC curves are drawn with `RocCurveDisplay` and an explicit figure instead of `plt.plot()`.
- The overfitting check compares train and test accuracy with a stated five-point threshold
  instead of an arbitrary 40-point one.
- Removed `streamlit-option-menu` and `streamlit-lottie`; navigation is native tabs.
