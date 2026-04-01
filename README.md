Hybrid Optimization–Ensemble Framework for AI-Assisted Diabetic Retinopathy Screening
📌 Overview
This repository implements a hybrid AI framework for diabetic retinopathy (DR) detection from retinal fundus images. The model integrates:
•	Deep feature extraction using EfficientNet-B0
•	Feature selection using Dynamic Grasshopper Optimization Algorithm (DGOA)
•	Stacked ensemble learning (SVM + Bayesian Network + Decision Tree + LightGBM)
________________________________________
⚙️ Project Structure
├── data/
├── preprocessing/
├── feature_extraction/
├── dgoa/
├── models/
├── ensemble/
├── evaluation/
├── scripts/
└── main.py
________________________________________
🚀 Installation
git clone https://github.com/ SaadDarwish /DGOA-DR-Detection.git
cd DGOA-DR-Detection
pip install -r requirements.txt
________________________________________
🧠 Pipeline Overview
1.	Data Preprocessing
2.	CNN Feature Extraction (EfficientNet-B0)
3.	Feature Selection (DGOA)
4.	Base Classifiers (SVM, BN, DT)
5.	Stacking Ensemble (LightGBM)
________________________________________
📊 Main Script
from preprocessing import preprocess_images
from feature_extraction import extract_features
from dgoa import DGOA
from models import train_base_models
from ensemble import train_meta_learner

# Step 1: Preprocessing
images = preprocess_images("data/")

# Step 2: Feature Extraction
features = extract_features(images)

# Step 3: Feature Selection
selector = DGOA()
selected_features = selector.select(features)

# Step 4: Train Base Models
base_outputs = train_base_models(selected_features)

# Step 5: Train Meta-Learner
final_model = train_meta_learner(base_outputs)
________________________________________
🧩 Key Modules
🔹 Preprocessing
def preprocess_images(path):
    # resize, grayscale, normalize
    return images
🔹 Feature Extraction
import tensorflow as tf

def extract_features(images):
    model = tf.keras.applications.EfficientNetB0(weights='imagenet', include_top=False, pooling='avg')
    return model.predict(images)
🔹 DGOA Feature Selection
class DGOA:
    def __init__(self, pop_size=30, iterations=50):
        self.pop_size = pop_size
        self.iterations = iterations

    def select(self, features):
        # simplified placeholder
        return features[:, :100]
🔹 Base Models
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def train_base_models(X):
    svm = SVC(probability=True)
    dt = DecisionTreeClassifier()

    svm.fit(X, y)
    dt.fit(X, y)

    return [svm.predict_proba(X), dt.predict_proba(X)]
🔹 Meta-Learner (LightGBM)
import lightgbm as lgb
import numpy as np


def train_meta_learner(base_outputs):
    X_meta = np.concatenate(base_outputs, axis=1)
    model = lgb.LGBMClassifier()
    model.fit(X_meta, y)
    return model
________________________________________
📈 Evaluation
from sklearn.metrics import accuracy_score, f1_score

preds = final_model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, preds))
print("F1:", f1_score(y_test, preds, average='weighted'))
________________________________________
🔁 Reproducibility
•	Random seed: 42
•	Fixed dataset splits provided
________________________________________
📎 Dataset
•	EyePACS dataset (Kaggle)
________________________________________
📜 License
MIT License
________________________________________
✉️ Contact
For questions: saad.darwish@alexu.edu.eg
________________________________________
🧪 Training Script (train.py)
import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
import lightgbm as lgb

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# -------------------------
# 1) Data Loading (placeholder)
# -------------------------
def load_data(data_dir):
    # Implement your loader: return images (N,H,W,3) and labels (N,)
    # Here we simulate
    X = np.load(os.path.join(data_dir, 'images.npy'))
    y = np.load(os.path.join(data_dir, 'labels.npy'))
    return X, y

# -------------------------
# 2) Preprocessing
# -------------------------
def preprocess(X):
    X = tf.image.resize(X, (512, 512)).numpy()
    X = X / 255.0
    return X

# -------------------------
# 3) Feature Extraction (EfficientNet-B0)
# -------------------------
def build_feature_extractor():
    base = tf.keras.applications.EfficientNetB0(
        weights='imagenet', include_top=False, pooling='avg', input_shape=(512,512,3)
    )
    return base

# -------------------------
# 4) DGOA (simplified practical version)
# -------------------------
class DGOA:
    def __init__(self, pop_size=30, iters=50, select_k=100):
        self.pop_size = pop_size
        self.iters = iters
        self.select_k = select_k

    def select(self, X, y):
        # Practical surrogate: select top-k by variance (replace with full DGOA if needed)
        var = np.var(X, axis=0)
        idx = np.argsort(var)[-self.select_k:]
        return X[:, idx], idx

# -------------------------
# 5) Base Learners
# -------------------------
def train_base_models(X, y, X_val):
    svm = SVC(C=1.0, kernel='rbf', probability=True, random_state=SEED)
    dt = DecisionTreeClassifier(max_depth=10, random_state=SEED)
    nb = GaussianNB()

    svm.fit(X, y)
    dt.fit(X, y)
    nb.fit(X, y)

    p_svm = svm.predict_proba(X_val)
    p_dt = dt.predict_proba(X_val)
    p_nb = nb.predict_proba(X_val)

    return np.concatenate([p_svm, p_dt, p_nb], axis=1), (svm, dt, nb)

# -------------------------
# 6) Stacking (OOF)
# -------------------------
def train_stacking(X, y):
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_preds = []

    for train_idx, val_idx in kf.split(X):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        preds, _ = train_base_models(X_tr, y_tr, X_val)
        oof_preds.append((val_idx, preds))

    # reorder
    meta_X = np.zeros((X.shape[0], oof_preds[0][1].shape[1]))
    for idx, preds in oof_preds:
        meta_X[idx] = preds

    # LightGBM meta-learner
    meta = lgb.LGBMClassifier(
        num_leaves=31,
        learning_rate=0.05,
        n_estimators=200,
        objective='multiclass',
        random_state=SEED
    )
    meta.fit(meta_X, y)

    return meta

# -------------------------
# Main Training Pipeline
# -------------------------
def main():
    X, y = load_data('data')
    X = preprocess(X)

    extractor = build_feature_extractor()
    feats = extractor.predict(X, batch_size=16, verbose=1)

    selector = DGOA()
    X_sel, idx = selector.select(feats, y)

    scaler = StandardScaler()
    X_sel = scaler.fit_transform(X_sel)

    meta_model = train_stacking(X_sel, y)

    os.makedirs('artifacts', exist_ok=True)
    np.save('artifacts/feature_idx.npy', idx)
    meta_model.booster_.save_model('artifacts/lightgbm.txt')

    print('Training complete!')

if __name__ == '__main__':
    main()
________________________________________
🧪 Testing Script (test.py)
import numpy as np
import tensorflow as tf
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler

# Load artifacts
idx = np.load('artifacts/feature_idx.npy')
meta = lgb.Booster(model_file='artifacts/lightgbm.txt')

# Dummy scaler (replace with saved scaler if persisted)
scaler = StandardScaler()

# Load test data
def load_test():
    X = np.load('data/test_images.npy')
    y = np.load('data/test_labels.npy')
    return X, y

# Preprocess
def preprocess(X):
    X = tf.image.resize(X, (512,512)).numpy()
    return X / 255.0

# Feature extractor
def extractor():
    return tf.keras.applications.EfficientNetB0(weights='imagenet', include_top=False, pooling='avg')

# Base models (retrain or load in practice)
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB


def get_base_preds(X):
    svm = SVC(probability=True)
    dt = DecisionTreeClassifier()
    nb = GaussianNB()

    svm.fit(X, y_train)
    dt.fit(X, y_train)
    nb.fit(X, y_train)

    return np.concatenate([
        svm.predict_proba(X),
        dt.predict_proba(X),
        nb.predict_proba(X)
    ], axis=1)

# Main
def main():
    X_test, y_test = load_test()
    X_test = preprocess(X_test)

    model = extractor()
    feats = model.predict(X_test)

    X_sel = feats[:, idx]
    X_sel = scaler.fit_transform(X_sel)

    meta_X = get_base_preds(X_sel)
    preds = meta.predict(meta_X)

    y_pred = np.argmax(preds, axis=1)

    acc = (y_pred == y_test).mean()
    print(f'Accuracy: {acc:.4f}')

if __name__ == '__main__':
    main()
________________________________________

