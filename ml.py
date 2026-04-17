# ============================================
# 📦 1. IMPORT LIBRARIES
# ============================================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix


# ============================================
# 📂 2. LOAD DATASET
# ============================================

data = pd.read_csv(r"C:\Users\hp\Downloads\seattle-weather.csv")
pd.read_csv("seattle-weather.csv")
print("First 5 Rows:\n", data.head())
print("\nDataset Info:\n")
print(data.info())


# ============================================
# 🔄 3. DATA PREPROCESSING
# ============================================

# Convert weather column to Rain (1 = rain, 0 = no rain)
data['Rain'] = data['weather'].apply(lambda x: 1 if x == 'rain' else 0)

# Check missing values
print("\nMissing Values:\n", data.isnull().sum())

# Drop missing values (if any)
data = data.dropna()


# ============================================
# 🎯 4. FEATURE SELECTION
# ============================================

X = data[['precipitation', 'temp_max', 'temp_min', 'wind']]
y = data['Rain']


# ============================================
# 🔀 5. TRAIN-TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ============================================
# 🌳 6. TRAIN MODEL (Decision Tree)
# ============================================

model = DecisionTreeClassifier()
model.fit(X_train, y_train)


# ============================================
# 📊 7. MODEL PREDICTION & ACCURACY
# ============================================

y_pred = model.predict(X_test)

print("\nDecision Tree Accuracy:", accuracy_score(y_test, y_pred))


# ============================================
# 📉 8. CONFUSION MATRIX
# ============================================

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)


# ============================================
# 🔁 9. LOGISTIC REGRESSION (MODEL COMPARISON)
# ============================================

model2 = LogisticRegression(max_iter=200)
model2.fit(X_train, y_train)

y_pred2 = model2.predict(X_test)

print("\nLogistic Regression Accuracy:", accuracy_score(y_test, y_pred2))


# ============================================
# 🧪 10. USER INPUT PREDICTION
# ============================================

print("\nEnter Weather Details:")

precipitation = float(input("Enter precipitation: "))
temp_max = float(input("Enter max temperature: "))
temp_min = float(input("Enter min temperature: "))
wind = float(input("Enter wind speed: "))

sample = pd.DataFrame([[precipitation, temp_max, temp_min, wind]],
                      columns=['precipitation', 'temp_max', 'temp_min', 'wind'])

prediction = model.predict(sample)

if prediction[0] == 1:
    print("🌧️ Rain Expected")
else:
    print("☀️ No Rain")


# ============================================
# 📈 11. DATA VISUALIZATION
# ============================================

# Histogram for precipitation
plt.hist(data['precipitation'])
plt.title("Precipitation Distribution")
plt.xlabel("Precipitation")
plt.ylabel("Frequency")
plt.show()

#temp vs rain
import matplotlib.pyplot as plt

plt.hist(data['precipitation'])
plt.title("Precipitation Distribution")
plt.xlabel("Precipitation")
plt.ylabel("Frequency")
plt.show()

#wind vs rain
plt.scatter(data['wind'], data['Rain'])
plt.title("Wind Speed vs Rain")
plt.xlabel("Wind Speed")
plt.ylabel("Rain")
plt.show()

#=============================================
#12.USER INPUT (FROM KEYBOARD)
#=============================================
import pandas as pd

print("\nEnter Weather Details:")

precipitation = float(input("Enter precipitation: "))
temp_max = float(input("Enter max temperature: "))
temp_min = float(input("Enter min temperature: "))
wind = float(input("Enter wind speed: "))

sample = pd.DataFrame([[precipitation, temp_max, temp_min, wind]],
                      columns=['precipitation', 'temp_max', 'temp_min', 'wind'])

prediction = model.predict(sample)

if prediction[0] == 1:
    print("🌧️ Rain Expected")
else:
    print("☀️ No Rain")


#============================
#optional
#============================
print("\nModel Comparison:")
print("Decision Tree Accuracy:", accuracy_score(y_test, y_pred))
print("Logistic Regression Accuracy:", accuracy_score(y_test, y_pred2))



import joblib
joblib.dump(model, "model.pkl")