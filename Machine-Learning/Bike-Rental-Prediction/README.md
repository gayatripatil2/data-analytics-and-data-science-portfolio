### Bike Rental Prediction Using Machine Learning

#### Project Overview
This project uses machine learning regression algorithms to predict daily bike rental demand from historical bike-sharing data. It explores how weather and calendar-related factors relate to rental demand and builds a model that can estimate the total number of daily rentals.

#### Project Objective
The objective is to develop and evaluate regression models for predicting daily bike rentals, identify useful demand-related features and select a model that can support bike availability and operational planning.

#### Datasets
The project uses the Bike Sharing dataset, which contains daily and hourly records collected from 2011 to 2012:
- **Daily dataset:** 731 records and 16 columns.
- **Hourly dataset:** 17,379 records and 17 columns.
- **Target variable:** `cnt`, the total number of bike rentals.

The daily dataset is used for model development. The prediction features include season, year, month, holiday, weekday, working-day status, weather situation, temperature, feels-like temperature, humidity and windspeed.

> Add the dataset source and attribution here if required by the dataset provider. The raw dataset is not included in this repository.

#### Project Approach
1. Load and inspect the dataset.
2. Check data types, missing values, duplicate records and target-variable consistency.
3. Perform exploratory data analysis (EDA) to study rental patterns and relationships.
4. Prepare the modelling data and remove columns that are unnecessary or would cause target leakage.
5. Split the daily observations chronologically into training and testing sets (80% training and 20% testing).
6. Apply one-hot encoding to categorical features and standard scaling to continuous numerical features.
7. Train and compare regression models.
8. Tune selected models using `GridSearchCV` and `TimeSeriesSplit`.
9. Evaluate the selected model and examine residuals and feature importance.
10. Save the trained model and preprocessing objects, then test predictions using historical and custom inputs.

#### Models Used

The following regression algorithms were evaluated:
- Linear Regression
- Ridge Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

The final selected model is a **Tuned Gradient Boosting Regressor**.

#### Model Performance

| Metric | Training | Testing |
|---|---:|---:|
| R² Score | 0.9530 | 0.6982 |
| MAE | 290.34 | 849.24 |
| RMSE | 387.50 | 1029.82 |

Best Gradient Boosting hyperparameters:

- `n_estimators`: 300
- `learning_rate`: 0.1
- `max_depth`: 2
- `min_samples_split`: 5
- `min_samples_leaf`: 3
- `subsample`: 1.0

The best cross-validation RMSE reported by the search was 1119.26.

The tuned Gradient Boosting model achieved the highest test R² and lowest test RMSE among the models evaluated. Ridge Regression achieved a slightly lower test MAE, so the selected model is not best on every metric. The gap between training and test performance indicates some overfitting.

#### Key Findings
- Average rental demand varies across seasons and months.
- Clear weather is associated with higher average rentals than adverse weather conditions.
- Temperature and feels-like temperature are among the most important model features.
- The model can generate predictions from both held-out dataset records and custom example inputs.

Feature importance indicates how the fitted model uses features; it does not establish that a feature causes changes in rental demand.

#### Conclusion
This project demonstrates an end-to-end machine learning workflow for daily bike rental demand prediction, including exploratory analysis, preprocessing, model comparison, hyperparameter tuning, evaluation, and prediction testing. The tuned Gradient Boosting Regressor achieved a test R² score of 0.6982. The results are promising, but the training–testing performance gap and the limited two-year dataset mean that further validation and newer data would be valuable before real-world deployment.

#### Limitations and Future Improvements
- The dataset covers only two years, which limits conclusions about longer-term trends.
- The model shows some overfitting.
- Preprocessing was fitted before the `TimeSeriesSplit` search in this project. For fully leakage-safe cross-validation, preprocessing should be placed inside a scikit-learn `Pipeline` and `ColumnTransformer` so each fold fits its own transformations.
- Future work could use more recent data, additional event and location features, and a leakage-safe time-series validation pipeline.
- The model uses observed weather-related input features; predictions require those input values to be available.

#### Tools and Technologies

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook
