import os
import cv2
import numpy as np
from tqdm import tqdm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis
import pywt
import joblib

# ================= CONFIG =================
BASE_DIR = os.path.dirname(__file__)
REAL_DIR = "celebdf_frames/real"
FAKE_DIR = "celebdf_frames/fake"
IMG_SIZE = 512
MODEL_FILE = os.path.join(BASE_DIR, "weights", "layer1_prnu_ultimate_model.pkl")  
# =========================================

def get_azimuthal_average(magnitude_spectrum):
    """Calculates the 1D power spectrum decay for advanced FFT analysis."""
    y, x = np.indices(magnitude_spectrum.shape)
    center = np.array([(y.max()-y.min())/2.0, (x.max()-x.min())/2.0])
    r = np.hypot(x - center[1], y - center[0])
    
    ind = np.argsort(r.flat)
    r_sorted = r.flat[ind]
    i_sorted = magnitude_spectrum.flat[ind]
    
    integer_r = r_sorted.astype(int)
    deltar = integer_r[1:] - integer_r[:-1]
    rind = np.where(deltar)[0]
    nr = rind[1:] - rind[:-1]
    
    csim = np.cumsum(i_sorted, dtype=float)
    tbin = csim[rind[1:]] - csim[rind[:-1]]
    radial_prof = tbin / nr
    
    # Return the mean and variance of the frequency decay
    return np.mean(radial_prof), np.var(radial_prof)

def extract_ultimate_features(img_path):
    """
    Maximum Feature Extractor.
    Forces PRNU dominance by extracting 200+ PRNU features.
    Secondary features act as supporting mechanisms.
    """
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        return None
        
    img_bgr = cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    img_ycbcr = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)

    features = []
    noise_channels = []

    # ==========================================
    # PRIMARY MECHANISM: HEAVY PRNU ANALYSIS (200+ Features)
    # ==========================================
    for channel in range(3):
        single_channel = img_rgb[:, :, channel].astype(np.float32)
        
        # Wavelet Noise Extraction
        coeffs = pywt.wavedec2(single_channel, 'db8', level=3)
        coeffs[0] = np.zeros_like(coeffs[0])
        noise = pywt.waverec2(coeffs, 'db8')
        noise_channels.append(noise)
        
        h, w = noise.shape
        # Upgraded to an 8x8 Grid (64 patches per color channel)
        patch_h, patch_w = h // 8, w // 8
        patch_variances = []
        
        for i in range(8):
            for j in range(8):
                patch = noise[i*patch_h:(i+1)*patch_h, j*patch_w:(j+1)*patch_w]
                patch_variances.append(np.var(patch))
                
        # Add all 64 individual patch variances directly to the feature list
        features.extend(patch_variances)
        
        noise_flat = noise.flatten()
        median_var = np.median(patch_variances)
        
        features.extend([
            np.var(noise_flat),                 
            skew(noise_flat),                   
            kurtosis(noise_flat),               
            np.max(patch_variances),            
            np.min(patch_variances),            
            np.max(patch_variances) / (median_var + 1e-10) 
        ])
        
    # Cross-Channel PRNU Correlation
    corr_rg = np.corrcoef(noise_channels[0].flatten(), noise_channels[1].flatten())[0, 1]
    corr_rb = np.corrcoef(noise_channels[0].flatten(), noise_channels[2].flatten())[0, 1]
    corr_gb = np.corrcoef(noise_channels[1].flatten(), noise_channels[2].flatten())[0, 1]
    features.extend([corr_rg, corr_rb, corr_gb])

    # ==========================================
    # SUPPORTING MECHANISM 1: ADVANCED FFT
    # ==========================================
    f_transform = np.fft.fft2(img_gray.astype(np.float32))
    f_shift = np.fft.fftshift(f_transform)
    magnitude_spectrum = np.abs(f_shift)
    
    center_h, center_w = IMG_SIZE//2, IMG_SIZE//2
    mask_size = 30
    magnitude_spectrum[center_h-mask_size:center_h+mask_size, center_w-mask_size:center_w+mask_size] = 0
    
    azi_mean, azi_var = get_azimuthal_average(magnitude_spectrum)
    features.extend([np.mean(magnitude_spectrum), np.max(magnitude_spectrum), azi_mean, azi_var])

    # ==========================================
    # SUPPORTING MECHANISM 2: ERROR LEVEL ANALYSIS (ELA)
    # ==========================================
    _, encoded_img = cv2.imencode('.jpg', img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    decoded_img = cv2.imdecode(encoded_img, 1)
    ela_diff = np.abs(img_bgr.astype(np.int16) - decoded_img.astype(np.int16))
    features.extend([np.mean(ela_diff), np.var(ela_diff), np.max(ela_diff)])

    # ==========================================
    # SUPPORTING MECHANISM 3: CHROMINANCE & BLUR
    # ==========================================
    cb_channel = img_ycbcr[:, :, 2]
    cr_channel = img_ycbcr[:, :, 1]
    laplacian_var = cv2.Laplacian(img_gray, cv2.CV_64F).var() # Blur detection
    
    features.extend([np.var(cb_channel), np.var(cr_channel), laplacian_var])

    return features

def process_folder(folder, label):
    X, y = [], []
    if not os.path.exists(folder):
        print(f"Warning: Folder {folder} not found.")
        return X, y
        
    for f in tqdm(os.listdir(folder), desc=f"Processing {label.upper()}"):
        path = os.path.join(folder, f)
        features = extract_ultimate_features(path)
        if features is not None:
            # Drop any images that resulted in corrupted math (NaNs)
            if not np.isnan(features).any():
                X.append(features)
                y.append(label)
    return X, y

def main():
    if os.path.exists(MODEL_FILE):
        print(f"\n✅ Found saved model! Loading {MODEL_FILE} instantly...")
        clf = joblib.load(MODEL_FILE)
    else:
        print("Extracting Massive PRNU-Dominant Feature Vectors...\n")
        print("⚠️ WARNING: With 50,000 images, this will take several hours. Do not close the terminal!\n")
        
        X_real, y_real = process_folder(REAL_DIR, "real")
        X_fake, y_fake = process_folder(FAKE_DIR, "fake")
        
        X = np.array(X_real + X_fake)
        y = np.array(y_real + y_fake)
        
        if len(X) == 0:
            raise RuntimeError("No valid images found. Check your folder paths!")

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        print("\nTraining Highly-Regularized HistGradientBoosting Classifier...")
        # L2 Regularization and Early Stopping ensure the model generalizes to outside images!
        clf = HistGradientBoostingClassifier(
            max_iter=500, 
            learning_rate=0.05, 
            l2_regularization=0.1,  
            early_stopping=True,    
            random_state=42
        )
        clf.fit(X_train, y_train)

        joblib.dump(clf, MODEL_FILE)
        print(f"\n✅ ULTIMATE MODEL SAVED AS: {MODEL_FILE}")
        print("You can now send this .pkl file to your teammate for Signal Level Integration!")

    # Matrix Evaluation
    if 'X_test' not in locals():
        print("\nTo generate a new matrix, delete the .pkl file and re-run!")
        return

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n================ RESULTS ================")
    print(f"Final Robust Accuracy: {acc * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    cm = confusion_matrix(y_test, y_pred, labels=["real", "fake"])
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Pred REAL", "Pred FAKE"], yticklabels=["True REAL", "True FAKE"])
    plt.title(f"Layer 1: PRNU-Dominant Engine\nAccuracy = {acc*100:.2f}%")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()