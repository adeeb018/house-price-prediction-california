# ==============================
# 1. Import Libraries
# ==============================
import numpy as np
import pandas as pd

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score


# ==============================
# 2. Load Dataset
# ==============================
data = fetch_california_housing()

df = pd.DataFrame(data.data, columns=data.feature_names)
df['Price'] = data.target


# ==============================
# 3. Feature Engineering
# ==============================

df['RoomsPerHousehold'] = df['AveRooms'] / df['AveOccup']
df['BedroomsPerRoom'] = df['AveBedrms'] / df['AveRooms']
df['PopulationPerHousehold'] = df['Population'] / df['AveOccup']


# ==============================
# 4. Define Features & Target
# ==============================

X = df.drop(['Price', 'Population', 'AveBedrms'], axis=1)
y = np.log1p(df['Price'])  # log transform target


# ==============================
# 5. Train-Test Split
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ==============================
# 6. Feature Scaling
# ==============================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ==============================
# 7. Polynomial Features
# ==============================

poly = PolynomialFeatures(degree=2, include_bias=False)

X_train_poly = poly.fit_transform(X_train_scaled)
X_test_poly = poly.transform(X_test_scaled)


# ==============================
# 8. Linear Regression
# ==============================

lr = LinearRegression()
lr.fit(X_train_poly, y_train)

lr_pred = lr.predict(X_test_poly)

lr_mse = mean_squared_error(y_test, lr_pred)
lr_r2 = r2_score(y_test, lr_pred)

print("📊 Linear Regression")
print("MSE:", lr_mse)
print("R2 Score:", lr_r2)


# ==============================
# 9. Ridge Regression
# ==============================

ridge = Ridge(alpha=10)  # you can tune alpha (1, 10, 50, 100)
ridge.fit(X_train_poly, y_train)

ridge_pred = ridge.predict(X_test_poly)

ridge_mse = mean_squared_error(y_test, ridge_pred)
ridge_r2 = r2_score(y_test, ridge_pred)

print("\n📊 Ridge Regression")
print("MSE:", ridge_mse)
print("R2 Score:", ridge_r2)


# ==============================
# 10. Compare Models
# ==============================

print("\n📊 Comparison")
print(f"Linear R2: {lr_r2:.4f}")
print(f"Ridge  R2: {ridge_r2:.4f}")