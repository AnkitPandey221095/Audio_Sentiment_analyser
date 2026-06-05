import librosa
import numpy as np

def extract_features(path, n_mfcc=40, max_len=200):
    
    audio, sr = librosa.load(path, sr=16000)

    # === remove noise + normalize volume ===
    audio = librosa.util.normalize(audio)

    # === feature extraction ===
    mfcc  = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    mel   = librosa.feature.melspectrogram(y=audio, sr=sr)

    feat = np.vstack([mfcc, delta, delta2, mel])
    feat = librosa.util.fix_length(feat, size=max_len, axis=1)

    # === SCALE TO TRAIN DISTRIBUTION ===
    feat = (feat - np.mean(feat)) / (np.std(feat) + 1e-8)

    return feat.T     # (200, 248)
