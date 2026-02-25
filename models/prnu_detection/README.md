# PRNU Detection Model

This directory contains the implementation for the PRNU (Photo-Response Non-Uniformity) based deepfake detection model.

## Structure
- `inference.py`: Main entry point for training or running evaluations.
- `test.py`: Script for testing the model on individual images.
- `weights/`: Stores the pre-trained `.pkl` model weights.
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
Run the inference script to evaluate or train:
```bash
python inference.py
```
By default, the script expects training data in `celebdf_frames/`. You can adjust paths in the `CONFIG` section of `inference.py`.

To test on a specific image, use:
```bash
python test.py
```
