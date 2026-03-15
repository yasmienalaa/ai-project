import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
import matplotlib.pyplot as plt
import os
from pathlib import Path

def handle_missing_values(df):
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype in ['float64', 'int64']:
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])
    return df


import pandas as pd

def detect_shifted_row(row):
    try:
        numeric_cols = ['Levy', 'Cylinders', 'Airbags', 'Prod. year', 'Doors', 'Mileage', 'Engine volume']
        categorical_cols = ['Manufacturer', 'Model', 'Category', 'Leather interior', 'Fuel type', 'Drive wheels', 'Gear box type', 'Color', 'Wheel']

        for col in numeric_cols:
            value = str(row[col])
            if pd.isna(row[col]) or value.replace('.', '').replace('-', '').isalpha():
                return True

        for col in categorical_cols:
            value = str(row[col])
            if pd.isna(row[col]) or value.isdigit():
                return True

        return False
    except:
        return True


def preprocess(df, is_train=True):
    df["Mileage"] = df["Mileage"].astype(str).str.replace("km", "").str.replace(",", "").str.strip()
    df["Mileage"] = pd.to_numeric(df["Mileage"], errors="coerce")
    df["Mileage"] = df["Mileage"].fillna(df["Mileage"].median())

    df["Cylinders"] = pd.to_numeric(df["Cylinders"], errors="coerce")
    df["Cylinders"] = df["Cylinders"].fillna(df["Cylinders"].median())

    df["Prod. year"] = pd.to_numeric(df["Prod. year"], errors="coerce")
    df["Prod. year"] = df["Prod. year"].fillna(df["Prod. year"].median())
    df["Prod. year"] = df["Prod. year"].astype(float)

    df["IsTurbo"] = df["Engine volume"].astype(str).str.contains("turbo", case=False, na=False).astype(int)
    df["Engine volume"] = df["Engine volume"].astype(str).str.lower().str.replace("turbo", "").str.strip()
    df["Engine volume"] = pd.to_numeric(df["Engine volume"], errors="coerce")
    df["Engine volume"] = df["Engine volume"].fillna(df["Engine volume"].median())

    df["Levy"] = df["Levy"].astype(str).str.replace("-", "NaN").str.strip()
    df["Levy"] = pd.to_numeric(df["Levy"], errors="coerce")
    df["Levy"] = df["Levy"].fillna(df["Levy"].median())

    df["Doors"] = df["Doors"].astype(str).str.extract(r"(\d+)").fillna(4).astype(int)
    df["Wheel"] = df["Wheel"].astype(str).str.lower().str.strip()

    df["Car Age"] = 2025 - df["Prod. year"]
    df["Log Mileage"] = np.log1p(df["Mileage"])

    for col in ["Levy", "Mileage", "Engine volume"]:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df[col] = df[col].clip(lower_bound, upper_bound)

    if "Price" in df.columns:
        df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
        df["Price"] = df["Price"].fillna(df["Price"].median())
        Q1 = df["Price"].quantile(0.25)
        Q3 = df["Price"].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df["Price"] = df["Price"].clip(lower_bound, upper_bound)

    return df

def plot_scatter(y_test, y_pred, model_name, test_df, save_path):
    fig, ax = plt.subplots(figsize=(8, 6))
    if y_test is not None:
        ax.scatter(y_test, y_pred, color='blue', alpha=0.6)
        ax.set_xlabel('Actual Price')
        ax.set_ylabel('Predicted Price')
        ax.set_title(f'{model_name}: Actual vs Predicted Prices')
    else:
        ax.scatter(test_df['Car Age'], y_pred, color='blue', alpha=0.6)
        ax.set_xlabel('Car Age')
        ax.set_ylabel('Predicted Price')
        ax.set_title(f'{model_name}: Predicted Prices vs Car Age')
    ax.grid(True)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close(fig)
    return fig

st.title("🚗 Car Price Prediction App")

model_choice = st.selectbox(
    "Choose a Model",
    ["Random Forest", "Polynomial Regression", "KNN", "Decision Tree", "SVM"]
)

train_file = Path("train_data.csv")
test_file = Path("test_data.csv")

if not train_file.exists() or not test_file.exists():
    st.error(f"🚨 Train or Test CSV file not found! Please ensure 'train_data.csv' and 'test_data.csv' are in the same folder as the script. Current directory: {os.getcwd()}")
else:
    try:
        train_df = pd.read_csv(train_file)
        test_df = pd.read_csv(test_file)

        train_df = handle_missing_values(train_df)
        test_df = handle_missing_values(test_df)
        train_df = preprocess(train_df)
        test_df = preprocess(test_df)

        train_df["is_shifted"] = train_df.apply(detect_shifted_row, axis=1)
        test_df["is_shifted"] = test_df.apply(detect_shifted_row, axis=1)
        train_df = train_df[~train_df["is_shifted"]].drop("is_shifted", axis=1)
        test_df = test_df[~test_df["is_shifted"]].drop("is_shifted", axis=1)



        cols = ['Category', 'Leather interior', 'Fuel type', 'Drive wheels', 'Gear box type', 'Color', 'Wheel']
        encoders = {}
        for col in cols:
            train_df[col] = train_df[col].astype(str).str.lower()
            test_df[col] = test_df[col].astype(str).str.lower()
            le = LabelEncoder()
            combined = pd.concat([train_df[col], test_df[col]], axis=0)
            le.fit(combined)
            train_df[col] = le.transform(train_df[col])
            test_df[col] = le.transform(test_df[col])
            encoders[col] = le

        for col in ['Manufacturer', 'Model']:
            mean_price = train_df.groupby(col)['Price'].mean()
            train_df[f'{col}_encoded'] = train_df[col].map(mean_price)
            test_df[f'{col}_encoded'] = test_df[col].map(mean_price).fillna(mean_price.mean())
            train_df.drop(columns=[col], inplace=True)
            test_df.drop(columns=[col], inplace=True)

        numeric_cols = ["Levy", "Cylinders", "Airbags", "Prod. year", "Doors", "Mileage", "Engine volume", "Car Age", "Log Mileage"]
        scaler = StandardScaler()
        train_df[numeric_cols] = scaler.fit_transform(train_df[numeric_cols])
        test_df[numeric_cols] = scaler.transform(test_df[numeric_cols])

        X_train = train_df.drop(columns=['Price'])
        y_train = train_df['Price']
        X_test = test_df.drop(columns=['Price'], errors='ignore')
        y_test = test_df.get('Price')

        if model_choice == "Random Forest":
            rf = RandomForestRegressor(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1)
            rf.fit(X_train, y_train)
            y_pred = rf.predict(X_test)
            mse = mean_squared_error(y_test, y_pred) if y_test is not None else None
            rmse = np.sqrt(mse) if mse is not None else None
            r2 = r2_score(y_test, y_pred) if y_test is not None else None

            st.success(f"✅ {model_choice} Model Trained!")
            if rmse is not None:
                st.write(f"📊 RMSE: {rmse:.2f}")
                st.write(f"📈 R² Score: {r2:.4f}")
            save_path = f"{model_choice}_scatter_plot.png"
            fig = plot_scatter(y_test, y_pred, model_choice, test_df, save_path)
            st.pyplot(fig)
            st.write(f"📸 Scatter plot saved as {save_path}")

        elif model_choice == "Polynomial Regression":
            poly_model = make_pipeline(
                StandardScaler(),
                PolynomialFeatures(degree=2, include_bias=False),
                LinearRegression()
            )
            poly_model.fit(X_train, y_train)
            y_pred = poly_model.predict(X_test)
            mse = mean_squared_error(y_test, y_pred) if y_test is not None else None
            rmse = np.sqrt(mse) if mse is not None else None
            r2 = r2_score(y_test, y_pred) if y_test is not None else None

            st.success(f"✅ {model_choice} Model Trained!")
            if rmse is not None:
                st.write(f"📊 RMSE: {rmse:.2f}")
                st.write(f"📈 R² Score: {r2:.4f}")
            else:
                test_df['Predicted_Price'] = y_pred
                test_df[['Predicted_Price']].to_csv("predictions.csv", index=False)
                st.write("✅ Predictions saved to predictions.csv")
            save_path = f"{model_choice}_scatter_plot.png"
            fig = plot_scatter(y_test, y_pred, model_choice, test_df, save_path)
            st.pyplot(fig)
            st.write(f"📸 Scatter plot saved as {save_path}")

        elif model_choice == "KNN":
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            knn_model = KNeighborsRegressor(n_neighbors=6, weights='distance')
            knn_model.fit(X_train_scaled, y_train)
            y_pred = knn_model.predict(X_test_scaled)
            mse = mean_squared_error(y_test, y_pred) if y_test is not None else None
            rmse = np.sqrt(mse) if mse is not None else None
            r2 = r2_score(y_test, y_pred) if y_test is not None else None

            st.success(f"✅ {model_choice} Model Trained!")
            if rmse is not None:
                st.write(f"📊 RMSE: {rmse:.2f}")
                st.write(f"📈 R² Score: {r2:.4f}")
            save_path = f"{model_choice}_scatter_plot.png"
            fig = plot_scatter(y_test, y_pred, model_choice, test_df, save_path)
            st.pyplot(fig)
            st.write(f"📸 Scatter plot saved as {save_path}")

        elif model_choice == "Decision Tree":
            model = DecisionTreeRegressor(criterion='squared_error', max_depth=14, min_samples_split=6, min_samples_leaf=10, random_state=50)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            mse = mean_squared_error(y_test, y_pred) if y_test is not None else None
            rmse = np.sqrt(mse) if mse is not None else None
            r2 = r2_score(y_test, y_pred) if y_test is not None else None

            st.success(f"✅ {model_choice} Model Trained!")
            if rmse is not None:
                st.write(f"📊 RMSE: {rmse:.2f}")
                st.write(f"📈 R² Score: {r2:.4f}")
            save_path = f"{model_choice}_scatter_plot.png"
            fig = plot_scatter(y_test, y_pred, model_choice, test_df, save_path)
            st.pyplot(fig)
            st.write(f"📸 Scatter plot saved as {save_path}")

        elif model_choice == "SVM":
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            svm_model = SVR(kernel='rbf', C=100, gamma='auto')
            svm_model.fit(X_train_scaled, y_train)
            y_pred = svm_model.predict(X_test_scaled)
            mse = mean_squared_error(y_test, y_pred) if y_test is not None else None
            rmse = np.sqrt(mse) if mse is not None else None
            r2 = r2_score(y_test, y_pred) if y_test is not None else None

            st.success(f"✅ {model_choice} Model Trained!")
            if rmse is not None:
                st.write(f"📊 RMSE: {rmse:.2f}")
                st.write(f"📈 R² Score: {r2:.4f}")
            else:
                test_df['Predicted_Price'] = y_pred
                test_df[['Predicted_Price']].to_csv("predictions.csv", index=False)
                st.write("✅ Predictions saved to predictions.csv")
            save_path = f"{model_choice}_scatter_plot.png"
            fig = plot_scatter(y_test, y_pred, model_choice, test_df, save_path)
            st.pyplot(fig)
            st.write(f"📸 Scatter plot saved as {save_path}")

    except Exception as e:
        st.error(f"🚨 An error occurred while processing the data: {str(e)}. Please check the file format and content.")