import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# -----------------------------
# 1. Generate synthetic dataset
# -----------------------------
np.random.seed(42)  # reproducibility

n = 100  # number of houses
square_footage = np.random.randint(800, 4000, n)
bedrooms = np.random.randint(1, 6, n)
bathrooms = np.random.randint(1, 4, n)

# Generate price with noise
price = (square_footage * 200) + (bedrooms * 10000) + (bathrooms * 5000) + np.random.randint(-20000, 20000, n)

# Create DataFrame
df = pd.DataFrame({
    "square_footage": square_footage,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "price": price
})

# Save dataset (if needed)
df.to_csv("house_prices.csv", index=False, sep="|")

print("Sample Data:\n", df.head(), "\n")

# -----------------------------
# 2. Define features & target
# -----------------------------
X = df[['square_footage', 'bedrooms', 'bathrooms']]
y = df['price']

# -----------------------------
# 3. Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 4. Train Linear Regression
# -----------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -----------------------------
# 5. Predictions & Evaluation
# -----------------------------
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("🔹 Predicted Prices (first 5):", y_pred[:5])
print("🔹 Actual Prices (first 5):", list(y_test[:5]))
print("📉 Mean Squared Error:", mse)
print("📈 R² Score:", r2, "\n")

# -----------------------------
# 6. Predict new house
# -----------------------------
new_house = [[2000, 3, 2]]  # 2000 sqft, 3 bedrooms, 2 bathrooms
predicted_price = model.predict(new_house)
print("🏠 Predicted Price for new house:", int(predicted_price[0]))

# -----------------------------
# 7. Visualization
# -----------------------------
plt.figure(figsize=(7,5))
plt.scatter(y_test, y_pred, color='blue', alpha=0.6, edgecolor="k")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')  # ideal line
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.show()
