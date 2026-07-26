# ML / Data Science Notebooks

Three notebooks, each demonstrating a different dimension of applied ML/DS work — deep learning on a small medical imaging dataset, geospatial exploratory data analysis, and a full classical-ML model-comparison + tuning pipeline.

## [`brain-tumor-detection.ipynb`](./brain-tumor-detection.ipynb)

Binary classification of brain MRI scans (tumor / no tumor) on a small 253-image dataset. Documents a real failure mode — a fully fine-tuned transfer-learning model overfit badly (validation accuracy fell *below* the 61% majority baseline) — and the fix: freezing the pretrained backbone and training only a small head. Reports stratified 5-fold cross-validation (**~88% mean accuracy**) and a held-out test evaluation (**~86-94% test accuracy**, run-to-run) with a full classification report and confusion matrix, plus an honest discussion of the dataset's limitations.

## [`king-county-housing.ipynb`](./king-county-housing.ipynb)

Geospatial EDA on ~21,600 King County, WA home sales. Builds a choropleth of median price-per-square-foot by zipcode, overlaid with major tech employer HQ locations (Microsoft, Amazon, Google, Meta, and others), to explore whether price patterns track proximity to those campuses. Includes an interactive Plotly map alongside static exports.

## [`titanic-survival-model.ipynb`](./titanic-survival-model.ipynb)

Predicts Titanic passenger survival with a proper model-selection workflow: cross-validates four model families (Logistic Regression, XGBoost, Random Forest, KNN), tunes the strongest candidate with `RandomizedSearchCV` across 7 hyperparameters, and confirms the result on a held-out test set (**~82-83% test accuracy**) — the full pipeline, not just a single fit.
