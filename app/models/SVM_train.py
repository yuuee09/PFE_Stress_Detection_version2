from imblearn.over_sampling import SMOTE 
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
import numpy as np

#charger les données 
print('----------------------Chargement des données---------------------------------------------')
X = np.load(r'C:\Users\PC\Desktop\PFE_Stress_Detection\data\features\X_melSpect.npy')
Y = np.load(r'C:\Users\PC\Desktop\PFE_Stress_Detection\data\processed\Y_labels.npy')
#SVM attend array 2D , on fait une vérification pour les MFCC qui ont taille 3D
print('-----------------------Vérification de la taille des Tableau (2D ou 3D)')
if len(X.shape)!=2:
    X=X.reshape(X.shape[0] , -1)
    print('Taille de tableau fixée avec succés (2D)!')
X_train , X_test , Y_train ,Y_test = train_test_split(X,Y,test_size=0.2 , random_state=42)
print('----------------------Equilibrage des classes avec SMOTE---------------------------------')

print(f'taille initiale des caractéristiques {X.shape}')

smote = SMOTE(random_state=42)

X_train_resampled , Y_train_resampled = smote.fit_resample(X_train , Y_train)
print('--------------------------------Equilibrage est fait avec succés !----------------------------')
print(f'taille initiale des caractéristiques {X.shape}')
print(f'taille finale des caractéristiques {X_train_resampled.shape}')


