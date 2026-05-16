import pandas as pd 
import os 
import numpy as np 
from tqdm import tqdm 
import librosa 
from sklearn.model_selection import train_test_split

# --- CONFIGURATION DES PATHS ---
root_project = r"C:\Users\X1\Downloads\PFE_Stress_Detection-main"
excel_path = r"C:\Users\X1\Downloads\Dataset_Final_1.xlsx"
# Chemins de sauvegarde
Path_X = os.path.join(root_project, "data", "processed", "X_data.npy")
Path_Y = os.path.join(root_project, "data", "processed", "Y_labels.npy")

def add_white_noise(y, noise_level=0.005):
    noise = np.random.randn(len(y))
    return y + noise * noise_level

def preprocessing(file_path):
    try: 
      #resampling
        y, sr = librosa.load(file_path, sr=16000, mono=True)
       #remove silence 
        y_trim, _ = librosa.effects.trim(y=y, top_db=20)
       #peak normalization 
        y_norm = y_trim / (np.max(np.abs(y_trim)) + 1e-9)
        #padding & truncate (3s)
        TARGET_LEN = 3 * sr 
        if len(y_norm) < TARGET_LEN: 
            y_fixed = np.pad(y_norm, (0, TARGET_LEN - len(y_norm)), mode='constant')
        else: 
            y_fixed = y_norm[:TARGET_LEN]
        return y_fixed
    except Exception: 
        return None

if __name__ == "__main__":
    df = pd.read_excel(excel_path)
    processed_audios = []
    labels = []
    
    print("--- Début du traitement ---")
    
    for index, row in tqdm(df.iterrows(), total=df.shape[0]):
        original_path = str(row['path_file']).replace('\\', '/')
        
        if 'ravdess_data' in original_path.lower():
            # On extrait uniquement la partie 'Actor_XX/fichier.wav'
            # On cherche l'index après 'Actor_' pour reconstruire proprement
            if 'Actor_' in original_path:
                parts = original_path.split('/')
                # On récupère les deux derniers éléments : ['Actor_XX', 'fichier.wav']
                sub_path = os.path.join(parts[-2], parts[-1])
                relative_path = os.path.join('ravdess_data', sub_path)
            else:
                continue
                
        else: # Cas CREMA-D
            clean = original_path.split('/')[-1] # On prend juste le nom du fichier .wav
            relative_path = os.path.join('Creama d', clean)
        
        # Construction du chemin final sans dossiers fantômes
        full_path = os.path.join(root_project, "data", "raw", relative_path)
        
        # Correction finale des slashes pour Windows
        full_path = os.path.normpath(full_path)
        
        label = row['stress_label_text']
        signal = preprocessing(full_path) 
        
        if signal is not None: 
            processed_audios.append(signal)
            labels.append(label)
            # # Augmentation
            # processed_audios.append(add_white_noise(signal))
            # labels.append(label)
        else:
            # Affiche le chemin testé si ça échoue pour vérifier manuellement
            if index % 500 == 0: # Pour ne pas spammer, on affiche une erreur de temps en temps
                print(f"\nIntrouvable : {full_path}")

    # --- SAUVEGARDE ---
    if len(processed_audios) > 0:
        os.makedirs(os.path.dirname(Path_X), exist_ok=True)
        np.save(Path_X, np.array(processed_audios))
        np.save(Path_Y, np.array(labels))
        print(f"\n Terminé ! {len(processed_audios)} échantillons sauvegardés.")
    else:
        print("\n Aucun fichier trouvé. Vérifie l'emplacement de tes dossiers data/raw/.")