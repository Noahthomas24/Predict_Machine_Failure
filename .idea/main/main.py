import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import kagglehub
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
# SMOTE
from imblearn.over_sampling import SMOTE
# Install: Kagglehub, Pandas, Scikit-learn, matplotlib, seaborn, os, numpy, imbalanced-learn


path_failure = kagglehub.dataset_download("shivamb/machine-predictive-maintenance-classification")
print("Path to failure dataset", path_failure)


csv_failure = None
for file in os.listdir(path_failure):
    if file.endswith(".csv"):
        csv_failure = os.path.join(path_failure, file)
        break

if csv_failure:
    print("Exact CSV file path found:", csv_failure)
    # file can safely be loaded
else:
    print("No CSV file found in the downloaded folder.")


# Preparing the data
df = pd.read_csv(csv_failure)
print("Data loaded correctly, Shape: ", df.shape)
print(df.columns) #Printing the columns. Very useful especially when testing on multiple different datasets.



# I want to average the last 5 readings on the machine, so that it doesnt show a random spike, but rather a progressive metric
df = df.sort_values(by=['Product ID'])
grouped = df.groupby('Product ID')
print("Shape efter rolling windows og dropna:", df.shape)


columns_to_drop = ["UDI", "Product ID","Type", "Failure Type"] #Making sure there are no columns with data that cant be read.
df = df.drop(columns=columns_to_drop)


X = df.drop(columns=['Target'])
y = df['Target']


#Training data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


#Jeg bruger SMOTE (Synthetic Minority Over-sampling Technique) fordi modellen ellers bare bliver ved med at gætte på non-failure, fordi der er overvælende mange non-failure instances i dataen.
# Dette gøres UDELUKKENDE på træningsdataen

print("Udfører SMOTE for at balancere datasættet...")
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)


print(f"Før SMOTE: {y_train.value_counts().to_dict()}")
print(f"Efter SMOTE: {y_train_smote.value_counts().to_dict()}")


print("Data prepared. Starting model training: ")


# Model Training
rf_model = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42)
rf_model.fit(X_train_smote, y_train_smote)

print("Model trained successfully")


#Evaluering af model
y_pred = rf_model.predict(X_test_scaled)
print("\n--- Model Evaluation ---")
print(classification_report(y_test, y_pred, target_names=['No Failure', 'Failure']))

y_pred_prob = rf_model.predict_proba(X_test_scaled)[:, 1] # Hent sandsynlighederne for Failure
custom_threshold = 0.1
y_pred_custom = (y_pred_prob >= custom_threshold).astype(int)

print(f"\n--- Model Evaluation (Med threshold {custom_threshold*100}%) ---")
print(classification_report(y_test, y_pred_custom, target_names=['No Failure', 'Failure']))



importances = rf_model.feature_importances_
# Sort by importance
indices = np.argsort(importances)[::-1]
feature_names = X.columns

print("\n--- Feature Importance Ranking ---")
for i in range(X.shape[1]):
    print(f"{i+1}. {feature_names[indices[i]]}: {importances[indices[i]]:.4f}")

# Plot features
plt.figure(figsize=(10, 8))
sns.barplot(x=importances[indices], y=[feature_names[i] for i in indices], hue=[feature_names[i] for i in indices], legend=False, palette="magma")
plt.title("Hvilke sensorer forudsiger bedst fejl?")
plt.xlabel("Vigtighed")
plt.ylabel("Sensor / Metric")
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.show()