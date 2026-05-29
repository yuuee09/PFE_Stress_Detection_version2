import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

print('--- Chargement des DATA SPLITS (0% Leakage) ---')
split_dir = r'C:\Users\X1\Downloads\PFE_Stress_Detection-main\data\processed\splits'

# Loading des données MFCC m l-splits folder jdad
X_train = np.load(os.path.join(split_dir, "X_train_mfcc.npy"))
Y_train = np.load(os.path.join(split_dir, "Y_train_mfcc.npy"))
X_val = np.load(os.path.join(split_dir, "X_val_mfcc.npy"))
Y_val_encoded = np.load(os.path.join(split_dir, "Y_val_mfcc.npy"))
X_test = np.load(os.path.join(split_dir, "X_test_mfcc.npy"))
Y_test_encoded = np.load(os.path.join(split_dir, "Y_test_mfcc.npy"))

# Recréer le LabelEncoder juste pour récupérer les classes originelles
Y_original = np.load(r'C:\Users\X1\Downloads\PFE_Stress_Detection-main\data\processed\Y_labels.npy')
labEnc = LabelEncoder()
labEnc.fit(Y_original)

print('--- Verification & Mean Pooling pour SVM (3D -> 2D) ---')
if len(X_train.shape) != 2:
    X_train = X_train.mean(axis=2)
    X_val = X_val.mean(axis=2)
    X_test = X_test.mean(axis=2)
    print('Taille de tableau fixée avec succés (2D)')

print('__________ Noramalisation  (Avant SMOTE) __________')

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print('______________ Equilibrage des classes avec SMOTE (Après Normalisation) ___________________')

print(f'Taille initiale de X_train : {X_train_scaled.shape}')
smote = SMOTE(random_state=42)
X_train_resampled, Y_train_resampled = smote.fit_resample(X_train_scaled, Y_train)
print(f'Taille finale de X_train mor SMOTE : {X_train_resampled.shape}')

print('____________ Entrainement dyal l-SVM _________________')

svm = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
svm.fit(X_train_resampled, Y_train_resampled)
print('Entrainement terminé ! ')

print('____________ Evaluation _________________')
Y_pred = svm.predict(X_test_scaled)
acc = accuracy_score(Y_test_encoded, Y_pred)
print(f'Accuracy Finale SVM : {acc*100:.2f}%')
print(classification_report(Y_test_encoded, Y_pred, target_names=labEnc.classes_))

# Matrice de confusion
cm = confusion_matrix(Y_test_encoded, Y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='coolwarm', xticklabels=labEnc.classes_, yticklabels=labEnc.classes_)
plt.title('Matrice de Confusion - SVM')
plt.ylabel('Réel')
plt.xlabel('Prédit')
plt.tight_layout()

# Sauvegarde
model_dir = r'C:\Users\X1\Downloads\PFE_Stress_Detection-main\models'
os.makedirs(model_dir, exist_ok=True)


plt.savefig(os.path.join(model_dir, 'confusion_matrix_svm.png'))
joblib.dump(svm, os.path.join(model_dir, 'svm_model.pkl'))
joblib.dump(scaler, os.path.join(model_dir, 'scaler.pkl'))
joblib.dump(labEnc, os.path.join(model_dir, 'label_encoder.pkl'))
print(f'Modèle sauvegardé dans : {model_dir}')
plt.show()