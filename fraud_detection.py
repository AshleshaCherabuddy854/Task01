import matplotlib
matplotlib.use('Agg')  
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils import resample
import joblib
df = pd.read_csv(r"C:\Users\Ashle\OneDrive\Desktop\OASIS\TASK-01\creditcard.csv") 
print("Dataset loaded successfully!")
df_majority = df[df['Class'] == 0]
df_minority = df[df['Class'] == 1]
df_minority_upsampled = resample(df_minority,
                                 replace=True,
                                 n_samples=len(df_majority),
                                 random_state=42)
df_balanced = pd.concat([df_majority, df_minority_upsampled])
df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)
print("\nBalanced class distribution:")
print(df_balanced['Class'].value_counts())
sample_frac = 0.2  
df_sample = df_balanced.sample(frac=sample_frac, random_state=42)
X = df_sample.drop(['Class', 'Time', 'Amount'], axis=1)
y = df_sample['Class']
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)
rf_model = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)
y_pred = rf_model.predict(X_test)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)
plt.figure(figsize=(6,5))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.colorbar()
classes = ['Legit','Fraud']
plt.xticks([0,1], classes)
plt.yticks([0,1], classes)
plt.xlabel("Predicted")
plt.ylabel("Actual")
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i,j], ha='center', va='center', color='red', fontsize=16)
plt.tight_layout()
plt.savefig("confusion_matrix.png")  
plt.close()
importances = rf_model.feature_importances_
feature_names = X.columns
feat_importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feat_importance_df = feat_importance_df.sort_values(by='Importance', ascending=False)
plt.figure(figsize=(10,6))
plt.barh(feat_importance_df['Feature'], feat_importance_df['Importance'], color='skyblue')
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Feature Importance")
plt.tight_layout()
plt.savefig("feature_importance.png")  
plt.close()
joblib.dump(rf_model, "fraud_detection_model.pkl")
print("\nModel saved as 'fraud_detection_model.pkl'.")
print("Confusion matrix and feature importance saved as PNGs. Script finished!")
