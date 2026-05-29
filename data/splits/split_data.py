import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

root_project = r"C:\Users\X1\Downloads\PFE_Stress_Detection-main"

print('--- Chargement des données clean (100% Real) ---')
X_mel = np.load(os.path.join(root_project, "data", "features", "X_melSpect.npy"))
X_mfcc = np.load(os.path.join(root_project, "data", "features", "X_mfcc.npy"))
Y = np.load(os.path.join(root_project, "data", "processed", "Y_labels.npy"))

# Encodage pour la stratification
labEnc = LabelEncoder()
Y_encoded = labEnc.fit_transform(Y) #[0,1,2]

# Fonction pour splitter et ajouter le bruit UNIQUEMENT sur le Train
def process_and_save_split(X_data, feature_name):
    print(f'\n--- Splitting & Augmentation pour {feature_name} ---')
    
    # 1. Splitting strict (No Leakage + 33.33% de stratification)
    X_train_full, X_test, Y_train_full, Y_test = train_test_split(
        X_data, Y_encoded, test_size=0.15, random_state=42, stratify=Y_encoded
    )
    X_train, X_val, Y_train, Y_val = train_test_split(
        X_train_full, Y_train_full, test_size=0.15, random_state=42, stratify=Y_train_full
    )

    # 2. Data Augmentation (Uniquement sur Train)
    def add_white_noise(y, noise_level=0.005):
        noise = np.random.randn(*y.shape)
        return y + noise * noise_level

    X_train_augmented = add_white_noise(X_train)

    # Combiner le Train original et le Train bruité
    X_train_final = np.concatenate([X_train, X_train_augmented], axis=0)
    Y_train_final = np.concatenate([Y_train, Y_train], axis=0)

    # 3. Sauvegarde f dossier processed/splits
    out_dir = os.path.join(root_project, "data", "processed", "splits")
    os.makedirs(out_dir, exist_ok=True)

    np.save(os.path.join(out_dir, f"X_train_{feature_name}.npy"), X_train_final)
    np.save(os.path.join(out_dir, f"Y_train_{feature_name}.npy"), Y_train_final)
    np.save(os.path.join(out_dir, f"X_val_{feature_name}.npy"), X_val)
    np.save(os.path.join(out_dir, f"Y_val_{feature_name}.npy"), Y_val)
    np.save(os.path.join(out_dir, f"X_test_{feature_name}.npy"), X_test)
    np.save(os.path.join(out_dir, f"Y_test_{feature_name}.npy"), Y_test)
    
    print(f"Shapes finales {feature_name} -> Train: {X_train_final.shape} | Val: {X_val.shape} | Test: {X_test.shape}")

# Lancer la création des splits pour Mel-Spectrogram et MFCC
process_and_save_split(X_mel, "mel")
process_and_save_split(X_mfcc, "mfcc")

print("\n--- TOUS LES SPLITS ONT ÉTÉ GÉNÉRÉS SANS DATA LEAKAGE ! ---")