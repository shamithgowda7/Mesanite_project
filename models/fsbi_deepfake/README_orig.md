## Deepfake Detection Model: Integration and Usage Guide

This guide provides a comprehensive overview of how to set up, run, and integrate the FSBI-based deepfake detection model into your projects.

### 1. Project Structure for GitHub

For seamless integration and version control, it is recommended to organize your project directory as follows. The `models` directory should contain your trained model checkpoint.

```
your_project_root/
├── .gitignore
├── README.md
├── requirements.txt
├── inference_components.py
├── deepfake_inference.py
├── models/
│   └── fsbi_best_model.pth
├── data/
│   └── # Any sample input images for testing (e.g., sample_image.jpg)
└── # Other project files (e.g., notebooks, scripts, tests)
```

### 2. Step-by-Step Environment Setup

To ensure all necessary dependencies are installed and your environment is reproducible, follow these steps:

1.  **Clone the Repository (if applicable)**:
    ```bash
    git clone <your-repo-url>
    cd your_project_root
    ```

2.  **Create a Virtual Environment (Recommended)**:
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install Dependencies**:
    The `requirements.txt` file lists all the Python packages required. Install them using pip:
    ```bash
    pip install -r requirements.txt
    ```

### 3. Placing the Trained Model and Input Images

*   **Trained Model**: Ensure your best performing model checkpoint, `fsbi_best_model.pth`, is placed inside the `models/` subdirectory (`your_project_root/models/fsbi_best_model.pth`). This path is hardcoded in `deepfake_inference.py`.

*   **Input Images**: Place the image(s) you wish to analyze in a convenient location. For demonstration purposes, you can use the `data/` folder (e.g., `your_project_root/data/sample_image.jpg`).

    *   **Updating `deepfake_inference.py`**: Open `deepfake_inference.py` and modify the `SAMPLE_IMAGE_PATH` variable to point to the actual path of the image you want to test:
        ```python
        # deepfake_inference.py
        # ...
        SAMPLE_IMAGE_PATH = os.path.join(MODEL_DIR, 'data', 'my_test_image.jpg') # Update this path
        # ...
        ```

### 4. Running the `deepfake_inference.py` Script

This script demonstrates how to load the model and perform a prediction on a single image. Ensure your virtual environment is active and navigate to your `your_project_root` directory.

1.  **Execute the script**:
    ```bash
    python deepfake_inference.py
    ```

2.  **Example Output**:
    The script will output the device being used, confirmation of model loading, and the prediction result for your specified image:
    ```
    Using device: cuda
    ✅ Model loaded successfully from /content/drive/MyDrive/FSBI_Deepfake_Project/models/fsbi_best_model.pth

    Predicting for image: /content/drive/MyDrive/FSBI_Deepfake_Project/data/my_test_image.jpg

    --- Deepfake Detection Result ---
    Predicted Class: Fake
    Probability of Fake: 0.8765
    ```

### 5. Interpreting the Output

*   **Predicted Class**: Indicates whether the model classifies the input image as 'Real' or 'Fake' based on a 0.5 probability threshold.
*   **Probability of Fake**: This is the model's confidence (a value between 0 and 1) that the image is a deepfake. A higher value indicates higher confidence in the 'Fake' prediction.

### 6. Integration into Existing Project Workflows

The modular design of this deepfake detector facilitates easy integration:

*   **`inference_components.py`**: This file contains all the core model architecture (`FSBI_Detector`), data preprocessing (`inference_transform`), and FSBI pipeline logic (`fsbi_pipeline`, `create_sbi`, `dwt_features`). You can directly import these components into your own Python scripts or applications.

    ```python
    # In your_application.py
    from inference_components import FSBI_Detector, fsbi_pipeline, inference_transform
    # ... then load model and make predictions as shown in deepfake_inference.py
    ```

*   **`deepfake_inference.py`**: This script serves as a working example and a robust entry point. Its functions (`load_model`, `predict_image`) can be easily called from other scripts, command-line interfaces, or even integrated into web services (e.g., Flask, FastAPI) to provide deepfake detection as an API endpoint.

By following this guide, you can effectively deploy and leverage the deepfake detection capabilities within your broader applications.
