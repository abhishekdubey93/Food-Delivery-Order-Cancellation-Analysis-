# ==========================================
# Food Delivery Order Cancellation Analysis
# EDA + Machine Learning Prediction
# ==========================================

# -------- STEP 1: Import Libraries --------
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics import confusion_matrix, classification_report


# -------- STEP 2: Load Dataset --------
data = pd.read_csv("delivery_data_with_restaurants.csv")

print("\nFirst 5 rows of dataset:")
print(data.head())

# -------- STEP 3: Basic Information --------
print("\nDataset Information:")
print(data.info())
print("\nMissing Values:")
print(data.isnull().sum())

# -------- STEP 4: Cancellation Distribution (PUT IT HERE) --------
# Cancelled vs Delivered
print(data['is_canceled'].value_counts())

# Filter cancelled
cancelled_orders = data[data['is_canceled'] == True]

print("Total Cancelled Orders:", cancelled_orders.shape[0])

# Cancellation reasons
reason_count = cancelled_orders['cancel_reason'].value_counts()
print(reason_count)

print("\nCancelled vs Delivered Orders:")
print(data['is_canceled'].value_counts())

# -------- STEP 5: Filter Cancelled Orders --------
cancelled_orders = data[data['is_canceled'] == True]

print("Total Cancelled Orders:", cancelled_orders.shape[0])
print(cancelled_orders.head())

# -------- STEP 6: Cancellation Reason Analysis --------
reason_count = cancelled_orders['cancel_reason'].value_counts()

print("\nCancellation Reasons:")
print(reason_count)

top_reasons = reason_count.head(10)
# -------- STEP 7: Clean reason names --------
reason_map = {
    "Reassign": "Reassign",
    "Reassignment Request from SE portal.": "SE Portal Request",
    "Auto Reassignment basis Inaction. coreengine.tasks.repush_order_to_aa_bucket":
        "Auto Reassign (Inaction)"
}

clean_reasons = top_reasons.rename(index=reason_map)
# -------- STEP 8: PLOT Graph --------
plt.figure(figsize=(12, 6))
plt.barh(clean_reasons.index, clean_reasons.values)

#------STEP 9: ✅ Exact cutoff values
plt.xlim(180, 240)

plt.title("Food Order Cancellation Reasons", fontsize=16)
plt.xlabel("Number of Orders")
plt.ylabel("Cancellation Reason")

#-----------STEP 10: ✅ Show exact values on bars
for i, v in enumerate(clean_reasons.values):
    plt.text(v + 1, i, str(v), va='center')

plt.tight_layout()
plt.show()

# -------- STEP 11: Percentage Analysis --------
percentage = (reason_count / reason_count.sum()) * 100

print("\nCancellation Percentage Analysis:")
print(percentage)

# -------- LINEAR REGRESSION STEP 12: Predict Delivery Time --------

# Features and target
X_lr = data[['distance_km', 'restaurant_rating']]
y_lr = data['delivery_time']

# Train-test split
X_lr_train, X_lr_test, y_lr_train, y_lr_test = train_test_split(
    X_lr, y_lr, test_size=0.3, random_state=42
)

# Train Linear Regression model
lr_model = LinearRegression()
lr_model.fit(X_lr_train, y_lr_train)

# Prediction
y_lr_pred = lr_model.predict(X_lr_test)

# Evaluation
mse = mean_squared_error(y_lr_test, y_lr_pred)
r2 = r2_score(y_lr_test, y_lr_pred)

print("\nLinear Regression Results:")
print("Mean Squared Error:", mse)
print("R2 Score:", r2)


# -------- STEP 13: Encode Categorical Data --------
encoder = LabelEncoder()

data['payment_mode'] = encoder.fit_transform(data['payment_mode'])
data['order_status'] = encoder.fit_transform(data['order_status'])
# Delivered = 1, Cancelled = 0

# -------- STEP 14: Feature Selection --------
X = data[['delivery_time', 'distance_km', 'payment_mode', 'restaurant_rating']]
y = data['order_status']

# -------- STEP 15: Train-Test Split --------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# -------- STEP 16: Train ML Model --------
model = LogisticRegression()
model.fit(X_train, y_train)

# -------- STEP 17: Model Evaluation --------
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)

# -------- STEP 18 CONFUSION MATRIX --------
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Plot confusion matrix
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Cancelled', 'Delivered'],
            yticklabels=['Cancelled', 'Delivered'])

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Order Cancellation Prediction")
plt.show()

# -------- STEP 19: Predict New Order --------
# Format: [delivery_time, distance_km, payment_mode, restaurant_rating]
# payment_mode: Online=1, Cash=0

new_order = [[75, 14, 1, 3.0]]
prediction = model.predict(new_order)

print("\nPrediction for New Order:")
if prediction[0] == 0:
    print("❌ Order will be Cancelled")
else:
    print("✅ Order will be Delivered")

# -------- STEP 20: Conclusion --------
print("\nConclusion:")
print("EDA and Machine Learning successfully analyzed and predicted order cancellations.")
