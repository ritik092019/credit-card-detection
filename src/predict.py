import joblib
import numpy as np

# ------------------------------
# STEP 1: Load Model & Scaler
# ------------------------------
model = joblib.load("../models/fraud_model.pkl")
scaler = joblib.load("../models/scaler.pkl")

# ------------------------------
# STEP 2: Create Sample Input
# ------------------------------
# Random sample (same number of features = 30)
sample = np.random.rand(1, 30)

# ------------------------------
# STEP 3: Scale Input
# ------------------------------
sample_scaled = scaler.transform(sample)

# ------------------------------
# STEP 4: Predict
# ------------------------------
prediction = model.predict(sample_scaled)

# ------------------------------
# STEP 5: Output Result
# ------------------------------
if prediction[0] == 0:
    print("Transaction is NORMAL ✅")
else:
    print("Transaction is FRAUD ❌")