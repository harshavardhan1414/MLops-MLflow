import mlflow
import mlflow.sklearn
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

import dagshub
dagshub.init(repo_owner='pagoluharsha14', repo_name='MLops-MLflow', mlflow=True)

mlflow.set_tracking_uri("https://dagshub.com/pagoluharsha14/MLops-MLflow.mlflow")
wune=load_wine()
X=wune.data
Y=wune.target
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.10,random_state=42)
max_depth=10
n_estimators=5

# mlflow.set_experiment("exp2") creates exp if it present uses it else creates it
mlflow.set_experiment("exp 2")
with mlflow.start_run():
    rf=RandomForestClassifier(max_depth=max_depth,n_estimators=n_estimators,random_state=42)
    rf.fit(X_train,Y_train)
    y_pred=rf.predict(X_test)
    accuracy=accuracy_score(Y_test,y_pred)
    mlflow.log_metric("accuracy",accuracy)
    mlflow.log_param("max_depth",max_depth)
    mlflow.log_param("n_estimator",n_estimators)

    cm=confusion_matrix(Y_test,y_pred)
    plt.figure(figsize=(6,6))
    sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",xticklabels=wune.target_names,yticklabels=wune.target_names)
    plt.ylabel("actual")
    plt.xlabel("predicted")
    plt.title("confusin matrix")
    plt.savefig("confusion matrix.png")

    mlflow.log_artifact("confusion matrix.png")
    mlflow.log_artifact(__file__)

    mlflow.set_tags({"Author":"Harsha","Project":"wine classification"})
    mlflow.sklearn.log_model(rf,"Random forest-model")
    print(accuracy)