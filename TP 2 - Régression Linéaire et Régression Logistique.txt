# ==========================================================
# TP 2 : Régression linéaire et régression logistique
# Code complet (même logique que le TP)
# ==========================================================

# ==========================================================
# PARTIE 1 : REGRESSION LINEAIRE
# ==========================================================

# In[1] Importer les bibliothèques requises
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ----------------------------------------------------------
# In[2] Chargement du dataset auto-mpg.csv
# ----------------------------------------------------------

dataset_path = "auto-mpg.csv"

column_names = [
    'MPG',
    'Cylinders',
    'Displacement',
    'Horsepower',
    'Weight',
    'Acceleration',
    'Model Year',
    'Origin'
]

raw_dataset = pd.read_csv(
    dataset_path,
    names=column_names,
    na_values="?",
    comment='\t',
    sep=" ",
    skipinitialspace=True
)

# ----------------------------------------------------------
# In[3] Afficher les 5 premières lignes
# ----------------------------------------------------------
print("===== HEAD DATASET =====")
print(raw_dataset.head())

# ----------------------------------------------------------
# In[4] Copie du dataset
# ----------------------------------------------------------
dataSet = raw_dataset.copy()

# ----------------------------------------------------------
# In[5] Colonnes
# ----------------------------------------------------------
print("===== COLUMNS =====")
print(dataSet.columns)

# ----------------------------------------------------------
# In[6] Dimensions
# ----------------------------------------------------------
print("===== SHAPE =====")
print(dataSet.shape)

# ----------------------------------------------------------
# In[7] Valeurs manquantes
# ----------------------------------------------------------
print("===== NULL VALUES =====")
print(dataSet.isnull().sum())

# ----------------------------------------------------------
# In[8] Supprimer valeurs manquantes
# ----------------------------------------------------------
dataSet = dataSet.dropna()

# ----------------------------------------------------------
# In[9] Vérification
# ----------------------------------------------------------
print("===== NULL VALUES AFTER DROP =====")
print(dataSet.isnull().sum())

# ----------------------------------------------------------
# In[10] Pairplot
# ----------------------------------------------------------
sns.pairplot(dataSet)
plt.show()

# ----------------------------------------------------------
# In[11] Distribution MPG
# ----------------------------------------------------------
sns.histplot(dataSet["MPG"], kde=True)
plt.title("Distribution MPG")
plt.show()

# ----------------------------------------------------------
# In[12] Corrélation
# ----------------------------------------------------------
cor = dataSet.corr()
print("===== CORRELATION =====")
print(cor)

# ----------------------------------------------------------
# In[13] Heatmap
# ----------------------------------------------------------
sns.heatmap(cor, annot=True, cmap="coolwarm")
plt.title("Heatmap Corrélation")
plt.show()

# ----------------------------------------------------------
# In[14] X et Y
# ----------------------------------------------------------
X = dataSet.drop("MPG", axis=1)
Y = dataSet["MPG"]

# ----------------------------------------------------------
# In[15] Train / Test
# ----------------------------------------------------------
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.3, random_state=20
)

# ----------------------------------------------------------
# In[16] Modèle linéaire
# ----------------------------------------------------------
lin_model = LinearRegression()
lin_model.fit(X_train, Y_train)

# ----------------------------------------------------------
# In[17] Prédictions
# ----------------------------------------------------------
predictions = lin_model.predict(X_test)

# ----------------------------------------------------------
# In[18] Graphique réel / prédit
# ----------------------------------------------------------
plt.scatter(Y_test, predictions)
plt.xlabel("Valeurs réelles")
plt.ylabel("Valeurs prédites")
plt.title("Régression linéaire")
plt.show()

# ----------------------------------------------------------
# In[19] Evaluation
# ----------------------------------------------------------
print("===== REGRESSION LINEAIRE =====")
print("R2 Score :", r2_score(Y_test, predictions))
print("MSE :", mean_squared_error(Y_test, predictions))


# ==========================================================
# PARTIE 2 : REGRESSION LOGISTIQUE
# ==========================================================

# In[20] Import bibliothèques
from sklearn.linear_model import LogisticRegression
from sklearn import metrics

# ----------------------------------------------------------
# In[21] Charger binary.csv
# ----------------------------------------------------------
dataset = pd.read_csv("binary.csv")

# ----------------------------------------------------------
# In[22] Renommer colonnes
# ----------------------------------------------------------
dataset.columns = ["admit", "gre", "gpa", "prestige"]

# ----------------------------------------------------------
# In[23]
# ----------------------------------------------------------
print("===== SHAPE BINARY =====")
print(dataset.shape)

# ----------------------------------------------------------
# In[24]
# ----------------------------------------------------------
print("===== HEAD BINARY =====")
print(dataset.head())

# ----------------------------------------------------------
# In[25] Pairplot
# ----------------------------------------------------------
sns.pairplot(dataset)
plt.show()

# ----------------------------------------------------------
# In[26] Null values
# ----------------------------------------------------------
print("===== NULL VALUES =====")
print(dataset.isnull().sum())

# ----------------------------------------------------------
# In[27] Dummy variables
# ----------------------------------------------------------
dummy_ranks = pd.get_dummies(dataset['prestige'], prefix='prestige')

# ----------------------------------------------------------
# In[28]
# ----------------------------------------------------------
print(dummy_ranks.head())

# ----------------------------------------------------------
# In[29] Nouveau dataset
# ----------------------------------------------------------
a = ['admit', 'gre', 'gpa']
data = dataset[a].join(dummy_ranks.iloc[:, :])

# ----------------------------------------------------------
# In[30]
# ----------------------------------------------------------
print(data['admit'].value_counts())

# ----------------------------------------------------------
# In[31] Train / Test
# ----------------------------------------------------------
x = data.drop('admit', axis=1)
y = data['admit']

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.3, random_state=1
)

# ----------------------------------------------------------
# In[32] Modèle logistique
# ----------------------------------------------------------
logmodel = LogisticRegression(max_iter=1000)
logmodel.fit(x_train, y_train)

# ----------------------------------------------------------
# In[33] Coefficients
# ----------------------------------------------------------
print("Intercept :", logmodel.intercept_)
print("Coef :", logmodel.coef_)

# ----------------------------------------------------------
# In[36] Prediction
# ----------------------------------------------------------
y_pred = logmodel.predict(x_test)

# ----------------------------------------------------------
# In[37] Evaluation
# ----------------------------------------------------------
count_misclassified = (y_test != y_pred).sum()

print("===== REGRESSION LOGISTIQUE =====")
print("Échantillons mal classés :", count_misclassified)
print("Précision :", metrics.accuracy_score(y_test, y_pred))