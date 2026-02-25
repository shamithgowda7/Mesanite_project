import torch
from PIL import Image
import os
import sys

# Add the 'src' directory to sys.path to import components
script_dir = os.path.dirname(__file__)
src_dir = os.path.join(script_dir, 'src')
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from components import FSBI_Detector, fsbi_pipeline, inference_transform

def load_model(model_path, device):
    """
    Loads the pre-trained FSBI_Detector model.
    """
    model = FSBI_Detector().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"✅ Model loaded successfully from {model_path}")
    return model

def predict_image(model, image_path, device):
    """
    Performs deepfake detection on a single image.
    """
    if not os.path.exists(image_path):
        print(f"❌ Error: Image file not found at {image_path}")
        return None

    try:
        image = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"❌ Error loading image {image_path}: {e}")
        return None

    # Apply inference transform and FSBI pipeline
    input_tensor = inference_transform(image) # Applies T.Resize, T.ToTensor
    processed_input = fsbi_pipeline(input_tensor) # Applies SBI, DWT, T.Normalize

    # Add batch dimension and move to device
    processed_input = processed_input.to(device)

    with torch.no_grad():
        logits = model(processed_input) # Model outputs logits
        prediction = torch.sigmoid(logits) # Apply sigmoid to get probability

    # For binary classification, typically threshold at 0.5
    is_fake = (prediction > 0.5).item()
    probability = prediction.item()

    return {
        'predicted_class': 'Fake' if is_fake else 'Real',
        'probability_of_fake': probability
    }

if __name__ == '__main__':
    # --- Configuration ---
    BASE_DIR = os.path.dirname(__file__)
    WEIGHTS_DIR = os.path.join(BASE_DIR, 'weights')
    MODEL_FILE = 'fsbi_best_model.pth'
    MODEL_PATH = os.path.join(WEIGHTS_DIR, MODEL_FILE)

    # Example image path for demonstration.
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
    SAMPLE_IMAGE_PATH = os.path.join(DATA_DIR, 'sample_image.jpg')

    # Ensure a sample image exists for demonstration purposes
    # For a real scenario, the user would provide an actual image path.
    if not os.path.exists(SAMPLE_IMAGE_PATH):
        print(f"Warning: Sample image '{SAMPLE_IMAGE_PATH}' not found. Creating a dummy placeholder image.")
        dummy_image = Image.new('RGB', (380, 380), color = 'red')
        dummy_image.save(SAMPLE_IMAGE_PATH)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # --- Load Model ---
    model = load_model(MODEL_PATH, device)

    # --- Perform Prediction ---
    if model:
        print(f"\nPredicting for image: {SAMPLE_IMAGE_PATH}")
        result = predict_image(model, SAMPLE_IMAGE_PATH, device)

        if result:
            print("\n--- Deepfake Detection Result ---")
            print(f"Predicted Class: {result['predicted_class']}")
            print(f"Probability of Fake: {result['probability_of_fake']:.4f}")
        else:
            print("Prediction failed.")
    else:
        print("Model could not be loaded, prediction aborted.")
