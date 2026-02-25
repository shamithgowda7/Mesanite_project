# FSBI Deepfake Model

This directory contains the implementation for the FSBI (Frequency-based Source-to-Binary Integration) Deepfake detection model.

## Structure
- `inference.py`: Main entry point for running predictions.
- `src/`: Contains core components and model architecture.
- `weights/`: Stores the pre-trained `.pth` model weights.
- `requirements.txt`: Python package dependencies for this model.

## Setup
1. (Recommended) Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
Run the inference script to test on an image:
```bash
python inference.py
```
By default, it will look for images in a `data/` folder within this directory. You can modify `inference.py` to point to your specific image paths.
