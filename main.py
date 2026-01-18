from preprocess import load_data, extract_features
from model import train_model
from predict import predict_reviews
import joblib

print("Starting the fake review detection program...")

# Step 1: Load and preprocess
df = load_data('data/Reviews.csv')
df = extract_features(df)

# Step 2: Train the model
model = train_model(df)

# 🔥 Step 3: Save the trained model to file
joblib.dump(model, "model.pkl")

# Step 4: Predict and show suspicious reviews
flagged = predict_reviews(model, df)
print("\n--- Suspicious Reviews (Fake with >80% confidence) ---\n")
print(flagged.head(10))
