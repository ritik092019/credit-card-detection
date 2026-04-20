import pandas as pd
import joblib

# Import ML tools
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler


# ------------------------------
# STEP 1: Load Dataset
# ------------------------------
def load_data(path):
    print("📥 Loading dataset...")

    try:
        # Read CSV file
        df = pd.read_csv(path)

        print("✅ Dataset loaded successfully!\n")
        return df

    except Exception as e:
        # Handle error if file not found
        print("❌ Error loading dataset:", e)
        exit()


# ------------------------------
# STEP 2: Explore Data
# ------------------------------
def explore_data(df):
    # Display first 5 rows
    print("🔍 First 5 rows:")
    print(df.head())

    # Show dataset shape (rows, columns)
    print("\n📊 Dataset shape:", df.shape)

    # Show distribution of classes (0 = normal, 1 = fraud)
    print("\n⚖️ Class Distribution:")
    print(df['Class'].value_counts())


# ------------------------------
# STEP 3: Preprocess Data
# ------------------------------
def preprocess_data(df):
    print("\n🛠️ Preprocessing data...")

    # Separate features (X) and target (y)
    X = df.drop('Class', axis=1)
    y = df['Class']

    # Feature Scaling (IMPORTANT for Logistic Regression)
    scaler = StandardScaler()

    # Fit and transform the features
    X_scaled = scaler.fit_transform(X)

    print("✅ Data preprocessing completed!")

    # Return scaled features, target, and scaler
    return X_scaled, y, scaler


# ------------------------------
# STEP 4: Train-Test Split
# ------------------------------
def split_data(X, y):
    print("\n✂️ Splitting data...")

    # Split dataset into training and testing sets
    # stratify=y ensures class balance in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Display sizes
    print("Training size:", X_train.shape)
    print("Testing size:", X_test.shape)

    return X_train, X_test, y_train, y_test


# ------------------------------
# STEP 5: Train Model
# ------------------------------
def train_model(X_train, y_train):
    print("\n🤖 Training model...")

    # Initialize Logistic Regression model
    # max_iter increased to avoid convergence issues
    model = LogisticRegression(max_iter=1000)

    # Train model using training data
    model.fit(X_train, y_train)

    print("✅ Model trained successfully!")

    return model


# ------------------------------
# STEP 6: Evaluate Model
# ------------------------------
def evaluate_model(model, X_test, y_test):
    print("\n📈 Evaluating model...")

    # Make predictions on test data
    y_pred = model.predict(X_test)

    # Calculate accuracy
    print("\nAccuracy:", accuracy_score(y_test, y_pred))

    # Display confusion matrix
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Display precision, recall, F1-score
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))


# ------------------------------
# STEP 7: Save Model & Scaler
# ------------------------------
def save_model(model, scaler):
    print("\n💾 Saving model and scaler...")

    # Save trained model
    joblib.dump(model, "../models/fraud_model.pkl")

    # Save scaler (needed for prediction)
    joblib.dump(scaler, "../models/scaler.pkl")

    print("✅ Model and scaler saved successfully!")


# ------------------------------
# MAIN EXECUTION (Entry Point)
# ------------------------------
if __name__ == "__main__":

    # Step 1: Load data
    df = load_data("../data/creditcard.csv")

    # Step 2: Explore data
    explore_data(df)

    # Step 3: Preprocess data
    X, y, scaler = preprocess_data(df)

    # Step 4: Split data
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Step 5: Train model
    model = train_model(X_train, y_train)

    # Step 6: Evaluate model
    evaluate_model(model, X_test, y_test)

    # Step 7: Save model
    save_model(model, scaler)