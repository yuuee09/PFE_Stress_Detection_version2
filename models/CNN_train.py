import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Conv2D, MaxPooling2D, BatchNormalization,
                                     Dropout, Flatten, Dense, GlobalAveragePooling2D)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import joblib

print('--- Chargement des DATA SPLITS (0% Leakage) ---')
split_dir = r'C:\Users\X1\Downloads\PFE_Stress_Detection-main\data\processed\splits'

# Loading des données Mel-Spectrogram m splits folder
X_train = np.load(os.path.join(split_dir, "X_train_mel.npy"))
Y_train_encoded = np.load(os.path.join(split_dir, "Y_train_mel.npy"))
X_val = np.load(os.path.join(split_dir, "X_val_mel.npy"))
Y_val_encoded = np.load(os.path.join(split_dir, "Y_val_mel.npy"))
X_test = np.load(os.path.join(split_dir, "X_test_mel.npy"))
Y_test_encoded = np.load(os.path.join(split_dir, "Y_test_mel.npy"))

# Recréer le LabelEncoder pour récupérer les classes originelles
Y_original = np.load(r'C:\Users\X1\Downloads\PFE_Stress_Detection-main\data\processed\Y_labels.npy')
labEnc = LabelEncoder()
labEnc.fit(Y_original)
num_classes = len(labEnc.classes_)

print('--- Calcul des Class Weights (Pour gérer le déséquilibre proprement) ---')
# Calcul automatique des poids pour équilibrer la fonction de perte (Loss function)
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(Y_train_encoded),
    y=Y_train_encoded
)
class_weight_dict = dict(enumerate(class_weights))
print(f"Poids des classes : {class_weight_dict}")

print('--- Normalisation (Depuis Train uniquement) ---')
X_min, X_max = X_train.min(), X_train.max()
X_train = (X_train - X_min) / (X_max - X_min + 1e-9)
X_val = (X_val - X_min) / (X_max - X_min + 1e-9)
X_test = (X_test - X_min) / (X_max - X_min + 1e-9)

# Ajout du channel axis pr le CNN
X_train = X_train[..., np.newaxis]
X_val = X_val[..., np.newaxis]
X_test = X_test[..., np.newaxis]

print('--- Passage aux labels Categorical (One-Hot) ---')
Y_train = to_categorical(Y_train_encoded, num_classes=num_classes)
Y_val = to_categorical(Y_val_encoded, num_classes=num_classes)
Y_test = to_categorical(Y_test_encoded, num_classes=num_classes)

print(f"Final Shapes - Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}\n")

print('--- Construction du modèle CNN ---')
model = Sequential([
    # ----- Block 1 -----
    Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(128, 301, 1)),
    BatchNormalization(),
    Conv2D(32, (3, 3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Dropout(0.40),

    # ----- Block 2 -----
    Conv2D(64, (3, 3), activation='relu', padding='same'),
    BatchNormalization(),
    Conv2D(64, (3, 3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Dropout(0.40),

    # ----- Block 3 -----
    Conv2D(128, (3, 3), activation='relu', padding='same'),
    BatchNormalization(),
    Conv2D(128, (3, 3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Dropout(0.40),

    # ----- Classifier -----
    GlobalAveragePooling2D(),
    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.60),
    Dense(128, activation='relu'),
    Dropout(0.40),
    Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

print('--- Entraînement ---')
model_dir = r'C:\Users\X1\Downloads\PFE_Stress_Detection-main\models'
os.makedirs(model_dir, exist_ok=True)

callbacks = [
    EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=1),
    ModelCheckpoint(os.path.join(model_dir, 'cnn_best.keras'), save_best_only=True, verbose=1),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1)   

]

# Shuffle perfectly des données avant entraînement
indices = np.arange(X_train.shape[0])
np.random.seed(42)  
np.random.shuffle(indices)
 
X_train = X_train[indices]
Y_train = Y_train[indices]

# Utilisation de class_weight pour pénaliser les classes minoritaires
history = model.fit(
    X_train, Y_train,
    epochs=30,
    batch_size=64,
    validation_data=(X_val, Y_val),
    class_weight=class_weight_dict,
    callbacks=callbacks
)

print('--- Évaluation ---')
Y_pred_prob = model.predict(X_test)
Y_pred = np.argmax(Y_pred_prob, axis=1)
Y_true = np.argmax(Y_test, axis=1)

acc = accuracy_score(Y_true, Y_pred)
print(f'Accuracy : {acc*100:.2f}%')
print(classification_report(Y_true, Y_pred, target_names=labEnc.classes_))

cm = confusion_matrix(Y_true, Y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='coolwarm', xticklabels=labEnc.classes_, yticklabels=labEnc.classes_)
plt.title('Matrice de Confusion - CNN')
plt.ylabel('Réel')
plt.xlabel('Prédit')
plt.tight_layout()
plt.savefig(os.path.join(model_dir, 'confusion_matrix_cnn.png'))
plt.show()

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.title('Accuracy')
plt.xlabel('Epoch')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.title('Loss')
plt.xlabel('Epoch')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(model_dir, 'learning_curves_cnn.png'))
plt.show()

model.save(os.path.join(model_dir, 'cnn_model.keras'))
joblib.dump(labEnc, os.path.join(model_dir, 'label_encoder_cnn.pkl'))
print(f'Modèle sauvegardé : {model_dir}')