#Import

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score,classification_report
import joblib

#Load the data

X =np.load("data/X.npy")
Y =np.load("data/Y.npy")

print("Dataset shape: ",X.shape)
print("Labels shape: ",Y.shape)

#Split Data

X_train,X_test,Y_train,Y_test = train_test_split(
    X,Y,test_size=0.2,random_state=46
)

#Scale Feature
scalar = StandardScaler()
X_train=scalar.fit_transform(X_train)
X_test=scalar.transform(X_test)

#Train MLP Model

model=MLPClassifier(
    hidden_layer_sizes=(128,64),
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42
)

model.fit(X_train,Y_train)

#Acuuracy check

y_pred=model.predict(X_test)

accuracy = accuracy_score(Y_test,y_pred)
print("\nAccuracy Score: ",accuracy)
print("\nClassification Report: ")
print(classification_report(Y_test,y_pred))

#Save Model
joblib.dump(model,"model/shadow_clone_model.pkl")
joblib.dump(scalar,"model/shadow_clone_scalar.pkl")
