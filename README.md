# Car Price Prediction Project

## 1. Introduction
This project aims to predict car prices based on various features such as mileage, engine specifications, production year, and other attributes. We utilized multiple regression models to find the best fit and evaluated their performance.

---

## 2. Data Preprocessing
Before modeling, the dataset was thoroughly cleaned and prepared through the following steps:

- **Handling Missing Values**: 
  - Numerical missing values were filled with median values.
  - Categorical missing values were replaced by the mode.

- **Correcting Data Types**: 
  - Columns like Mileage, Cylinders, Production Year, Engine Volume, and Levy were converted to numeric types with proper cleaning (e.g., removing “km” from mileage).

- **Feature Engineering**: 
  - New features such as Car Age (calculated as 2025 minus production year) and Log Mileage (log-transformed mileage) were added to better capture relationships.

- **Outlier Treatment**: 
  - Extreme values in numerical columns were clipped using the Interquartile Range (IQR) method to reduce noise.

- **Encoding Categorical Features**: 
  - Label Encoding was applied to categorical variables.
  - Mean target encoding was used for manufacturer and model to preserve price-related information.

- **Scaling**: 
  - Numerical features were standardized using Standard Scaler to improve model convergence.

---

## 3. Exploratory Data Analysis (EDA)
We analyzed the dataset to understand how different features relate to each other and to the target variable (Price):

- There is a clear negative correlation between Mileage and Price, indicating that cars with higher mileage tend to be cheaper.
- Engine Volume and Number of Cylinders are positively correlated with price — bigger engines generally increase the car’s value.
- The Production Year is a significant factor, with newer cars priced higher.
- Categorical variables such as Fuel Type, Gearbox Type, and Leather Interior also influence prices, but their impact is less than the continuous variables.
- Visualization techniques like scatter plots, histograms, and correlation heatmaps were used to validate these insights and detect outliers or patterns.

---

## 4. Modeling and Hyperparameters
We trained and evaluated five different regression models to predict car prices. The chosen models and their tuned hyperparameters are:

| Model                  | Key Hyperparameters                                                                 |
|------------------------|-------------------------------------------------------------------------------------|
| Random Forest          | `n_estimators=200`, `max_depth=20`, `random_state=42`                             |
| Polynomial Regression   | `Degree=2`, with StandardScaler and LinearRegression                                |
| K-Nearest Neighbors    | `n_neighbors=6`, `weights='distance'`                                             |
| Decision Tree          | `criterion='squared_error'`, `max_depth=14`, `min_samples_split=6`, `min_samples_leaf=10`, `random_state=50` |
| Support Vector Machine  | `kernel='rbf'`, `C=100`, `gamma='auto'`                                          |

---

## 5. Additional Techniques to Enhance Results
- Feature scaling was applied to models sensitive to feature magnitude (KNN, SVM, Polynomial Regression).
- Outlier removal helped improve model robustness by preventing extreme values from skewing predictions.
- Mean encoding for categorical variables like Manufacturer and Model helped capture pricing trends that simple label encoding might miss.
- Feature engineering, such as adding Car Age and Log Mileage, provided non-linear relationships useful for models.

---

## 6. Conclusion
Through careful preprocessing, exploratory data analysis, and hyperparameter tuning, we successfully developed multiple predictive models for car prices. The Random Forest and Polynomial Regression models showed strong performance based on RMSE and R² scores. The inclusion of engineered features and proper handling of categorical variables greatly improved accuracy. Future work can focus on expanding the dataset, exploring ensemble methods, and integrating more advanced feature selection techniques.
