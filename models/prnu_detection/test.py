import os
import numpy as np
import joblib

# This magically imports your ultimate feature extraction function
# directly from your existing inference.py without modifying it!
from inference import extract_ultimate_features

BASE_DIR = os.path.dirname(__file__)
MODEL_FILE = os.path.join(BASE_DIR, "weights", "layer1_prnu_ultimate_model.pkl")

def main():
    print("\n" + "="*50)
    print("🤖 ULTIMATE LAYER 1: SINGLE IMAGE TESTER 🤖")
    print("="*50)

    # 1. Load the trained model brain
    if not os.path.exists(MODEL_FILE):
        print(f"❌ Error: '{MODEL_FILE}' not found!")
        print("Please make sure your massive 50,000 image training has finished and saved the model.")
        return

    print(f"Loading AI Engine from {MODEL_FILE}...")
    try:
        clf = joblib.load(MODEL_FILE)
        print("✅ Model loaded successfully!\n")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return

    # 2. Interactive Testing Loop
    while True:
        # Ask for an image path
        img_path = input("Enter image path to test (or press Enter to quit): ").strip()
        
        # This removes quotes if you drag-and-drop the image file into the terminal
        img_path = img_path.strip('"').strip("'")

        # Exit condition
        if not img_path:
            print("Exiting Layer 1 Tester. Good luck integrating this with your friend!")
            break

        if not os.path.exists(img_path):
            print("❌ Error: File not found. Please check the path and try again.\n")
            continue

        print("🔍 Extracting 200+ PRNU & Supporting Features (This might take a second)...")
        features = extract_ultimate_features(img_path)
        
        if features is None:
            print("❌ Error: Could not read or process the image.\n")
            continue
            
        if np.isnan(features).any():
            print("❌ Error: Mathematical corruption (NaN) detected during extraction. Try a different image.\n")
            continue

        # Format features for the AI (scikit-learn expects a 2D array)
        features_array = np.array(features).reshape(1, -1)

        # 3. Get Prediction & Confidence
        prediction = clf.predict(features_array)[0]
        probabilities = clf.predict_proba(features_array)[0]

        # Calculate exact percentage of the winning prediction
        class_index = np.where(clf.classes_ == prediction)[0][0]
        confidence = probabilities[class_index] * 100

        # 4. Display Results beautifully
        print("\n" + "-"*40)
        if prediction == "fake":
            print(f"🚨 PREDICTION : {prediction.upper()}")
        else:
            print(f"✅ PREDICTION : {prediction.upper()}")
        
        print(f"📊 CONFIDENCE : {confidence:.2f}%")
        print("-" * 40 + "\n")

if __name__ == "__main__":
    main()