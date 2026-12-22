# Maritime accident severity prediction

End-to-end machine learning pipeline that predicts the severity of a maritime accident (4 classes) from information available before the incident: vessel type, voyage context, location, time and weather and sea conditions.

## Data

4,068 maritime accident records with 72 columns. The four severity classes are very unbalanced:

| Class | Records | Share |
| :-- | --: | --: |
| Marine incident | 252 | 6% |
| Less serious | 2,293 | 56% |
| Serious | 1,394 | 34% |
| Very serious | 129 | 3% |

The data file (`DATA_MARINE_ACCIDENTS_TRI.csv`) is not included in this repository.

## Method

- **Leakage audit:** 26 columns known only after the accident (casualties, damage, pollution, investigation results, a numeric copy of the target) are removed before any modelling.
- **Features:** 49 features (15 numeric, 34 categorical), with sine and cosine encoding for the hour, day, week and month.
- **Preprocessing** inside a scikit-learn `Pipeline` with a `ColumnTransformer` (median or most-frequent imputation, scaling, ordinal encoding), so nothing leaks between cross-validation folds.
- **Model selection:** 7 models compared by stratified 5-fold cross-validation on balanced accuracy, which suits unbalanced classes: majority baseline, logistic regression, extra trees, random forest, gradient boosting, XGBoost and LightGBM.
- **Tuning:** grid search over 36 LightGBM configurations (180 fits).

## Results

Cross-validation, balanced accuracy (random guessing between 4 classes gives 0.25):

| Model | Mean | Std |
| :-- | --: | --: |
| LightGBM | 0.449 | 0.025 |
| Gradient boosting | 0.439 | 0.038 |
| XGBoost | 0.431 | 0.034 |
| Extra trees | 0.426 | 0.027 |
| Logistic regression | 0.420 | 0.040 |
| Majority baseline | 0.250 | 0.000 |

Tuned LightGBM on the held-out test set (814 records):

- **Balanced accuracy 0.44**, accuracy 0.68, **macro AUC (one-vs-rest) 0.81**.
- The two large classes are predicted well (F1 0.75 for less serious, 0.63 for serious). The two rare classes are not: recall is 0.20 for marine incidents and 0.15 for very serious accidents.
- The most used features are wind speed and gusts, temperature, location, place on board and craft type.

## Limitations

- The rare classes are poorly detected despite class weighting. Resampling or a cost-sensitive threshold would be the next step.
- The train/test split is random, not chronological. Training on earlier years and testing on later ones would better match real use.

## Files

| File | Content |
| :-- | :-- |
| `marine_accident_ml.ipynb` | Full executed pipeline: leakage audit, EDA, preprocessing, cross-validation, tuning, test evaluation and model export |
| `maritime_accident_app.py` | Streamlit prototype that loads the exported model and predicts severity from user inputs, with a map of the location |

## Run it

```bash
pip install pandas numpy scikit-learn xgboost lightgbm matplotlib seaborn joblib
jupyter nbconvert --to notebook --execute marine_accident_ml.ipynb   # needs the data file; writes best_model.pkl

pip install streamlit folium streamlit-folium
streamlit run maritime_accident_app.py
```

**Note on the app:** it is a prototype. Some of its input options (for example the sea areas) do not yet use the same category names as the training data, so the model treats them as unknown values. Its predictions are for demonstration only.
