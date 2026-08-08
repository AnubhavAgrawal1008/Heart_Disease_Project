import os
import wave
import struct
import numpy as np
try:
    import cv2
except ImportError:
    cv2 = None
import joblib
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

def extract_audio_features_single(filepath):
    """Extracts signal, frequency spectrum, and energy features from a single .wav audio file."""
    if not os.path.exists(filepath):
        return np.zeros(16)
        
    try:
        with wave.open(filepath, 'r') as wf:
            n_frames = wf.getnframes()
            sr = wf.getframerate()
            frames = wf.readframes(n_frames)
            samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            
        if len(samples) == 0:
            return np.zeros(16)
            
        # Time-domain features
        rms_energy = np.sqrt(np.mean(samples ** 2))
        std_energy = np.std(samples)
        max_amp = np.max(np.abs(samples))
        zcr = np.mean(samples[:-1] * samples[1:] < 0)
        
        # Frequency-domain features (FFT spectrum energy bands)
        fft_vals = np.abs(np.fft.rfft(samples))
        fft_freqs = np.fft.rfftfreq(len(samples), 1.0 / sr)
        
        # Frequency band energies
        low_band = np.mean(fft_vals[(fft_freqs >= 20) & (fft_freqs < 150)])
        mid_band = np.mean(fft_vals[(fft_freqs >= 150) & (fft_freqs < 350)])
        high_band = np.mean(fft_vals[(fft_freqs >= 350) & (fft_freqs < 1000)])
        
        spectral_centroid = np.sum(fft_freqs * fft_vals) / (np.sum(fft_vals) + 1e-8)
        
        # Autocorrelation for pulse periodicity
        autocorr = np.correlate(samples, samples, mode='full')
        autocorr = autocorr[len(autocorr)//2:]
        peak_autocorr = np.max(autocorr[100:1000]) if len(autocorr) > 1000 else 0
        
        # Quantiles
        q25, q50, q75 = np.percentile(samples, [25, 50, 75])
        
        feat = np.array([
            rms_energy, std_energy, max_amp, zcr,
            low_band, mid_band, high_band, spectral_centroid,
            peak_autocorr, q25, q50, q75,
            np.sum(fft_vals[:100]), np.sum(fft_vals[100:300]),
            np.std(fft_vals), float(len(samples))
        ])
        return np.nan_to_num(feat)
    except Exception as e:
        return np.zeros(16)

def extract_video_features_single(filepath, target_frames=15):
    """Extracts motion vector variances and temporal intensity dynamics from a cardiac .mp4 video."""
    if cv2 is None or not os.path.exists(filepath):
        return np.zeros(12)

        
    try:
        cap = cv2.VideoCapture(filepath)
        frames = []
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if len(frame.shape) == 3:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frames.append(frame)
        cap.release()
        
        if len(frames) < 2:
            return np.zeros(12)
            
        frames = frames[:target_frames]
        frames_arr = np.array(frames, dtype=np.float32) / 255.0
        
        # Temporal frame differences (motion velocity of cardiac contraction)
        frame_diffs = np.abs(frames_arr[1:] - frames_arr[:-1])
        motion_mean = np.mean(frame_diffs)
        motion_std = np.std(frame_diffs)
        motion_max = np.max(frame_diffs)
        
        # Spatial intensity statistics
        mean_intensity = np.mean(frames_arr)
        std_intensity = np.std(frames_arr)
        
        # Center cavity vs myocardium ring ratio (simulating wall contraction)
        h, w = frames[0].shape
        c_y, c_x = h // 2, w // 2
        center_region = frames_arr[:, c_y-15:c_y+15, c_x-15:c_x+15]
        outer_region = frames_arr[:, c_y-40:c_y+40, c_x-40:c_x+40]
        
        center_mean = np.mean(center_region)
        outer_mean = np.mean(outer_region)
        contraction_ratio = center_mean / (outer_mean + 1e-6)
        
        feat = np.array([
            motion_mean, motion_std, motion_max,
            mean_intensity, std_intensity, center_mean, outer_mean, contraction_ratio,
            np.max(frames_arr) - np.min(frames_arr),
            np.std(np.mean(frames_arr, axis=(1, 2))),  # Frame-to-frame intensity variance
            np.max(np.mean(frame_diffs, axis=(1, 2))),
            float(len(frames))
        ])
        return np.nan_to_num(feat)
    except Exception as e:
        return np.zeros(12)

def extract_ecg_features_single(filepath, size=(32, 32)):
    """Extracts flattened normalized image features from ECG trace plot."""
    if not os.path.exists(filepath):
        return np.zeros(size[0] * size[1])
    try:
        img = Image.open(filepath).convert('L').resize(size)
        return (np.array(img, dtype=np.float32) / 255.0).flatten()
    except Exception:
        return np.zeros(size[0] * size[1])

def main():
    print("=" * 60)
    print("  TRAINING MULTIMODAL NON-TABULAR MODEL (Audio, Video, Text, ECG)")
    print("=" * 60)
    
    csv_path = "multimodal_media_dataset.csv"
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found. Running generate_audio_video_text_data.py first...")
        import generate_audio_video_text_data
        generate_audio_video_text_data.main()
        
    df = pd.read_csv(csv_path)
    print(f"Loaded manifest with {len(df)} patient records.")
    
    # 1. Extract Audio Features
    print("Extracting Audio features (PCG heart sounds)...")
    audio_feats = np.array([extract_audio_features_single(p) for p in df['audio_path']])
    
    # 2. Extract Video Features
    print("Extracting Video features (Cardiac Ultrasound motion clips)...")
    video_feats = np.array([extract_video_features_single(p) for p in df['video_path']])
    
    # 3. Extract Text Features (TF-IDF Vectorizer)
    print("Extracting Text features (Clinical narrative notes)...")
    vectorizer = TfidfVectorizer(max_features=30, stop_words='english', ngram_range=(1, 2))
    text_feats = vectorizer.fit_transform(df['clinical_text'].fillna('')).toarray()
    
    # 4. Extract ECG Image Features
    print("Extracting ECG Image features...")
    ecg_feats = np.array([extract_ecg_features_single(p) for p in df['ecg_path']])
    
    # Combine All Non-Tabular Features
    X_raw = np.hstack([audio_feats, video_feats, text_feats, ecg_feats])
    y = df['target_cardio'].values
    
    print(f"Combined Feature Matrix Shape: {X_raw.shape}")
    print(f"  - Audio features shape : {audio_feats.shape}")
    print(f"  - Video features shape : {video_feats.shape}")
    print(f"  - Text features shape  : {text_feats.shape}")
    print(f"  - ECG features shape   : {ecg_feats.shape}")
    
    # Scale Features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    
    # Train / Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Model Training
    print("\nTraining Multimodal MLP Neural Network...")
    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32), activation='relu', solver='adam',
        max_iter=40, random_state=42
    )
    mlp.fit(X_train, y_train)
    
    print("Training Multimodal Random Forest...")
    rf = RandomForestClassifier(n_estimators=25, max_depth=6, random_state=42)
    rf.fit(X_train, y_train)
    
    # Stacking Model
    print("Building Final Stacking Classifier...")
    stack = StackingClassifier(
        estimators=[('mlp', mlp), ('rf', rf)],
        final_estimator=LogisticRegression(),
        cv=2
    )
    stack.fit(X_train, y_train)

    
    y_pred = stack.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"\n{'='*60}")
    print("  MULTIMODAL NON-TABULAR MODEL RESULTS")
    print(f"{'='*60}")
    print(f"  Stacking Model Accuracy : {acc * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Normal / Healthy', 'Abnormal / Heart Disease']))
    print(f"{'='*60}")
    
    # Save artifacts
    joblib.dump(stack, "non_tabular_heart_model.pkl")
    joblib.dump(scaler, "media_scaler.pkl")
    joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
    print("Successfully saved artifacts: 'non_tabular_heart_model.pkl', 'media_scaler.pkl', 'tfidf_vectorizer.pkl'")

if __name__ == "__main__":
    main()
