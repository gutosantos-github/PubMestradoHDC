from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, matthews_corrcoef

from datasets_classes.bccc_cic_ids2017_class import Bccc_cic_ids2017
from datasets_classes.botNetIot_L01_class import BotNetIot
from datasets_classes.cic_ids_2017_class import Cic_ids_2017
from datasets_classes.unsw_nb15_class import Unsw_nb15
from datasets_classes.ids_class_malicious import IntrusionDetection
from datasets_classes.nsl_kdd_class import Nslkdd

from time import time, sleep
import pandas as pd
import numpy as np
import os

test_size = 0.3
n_runs = 3

datasets = {
    # "malicious": IntrusionDetection(),
    "nsl_kdd": Nslkdd(),
    # "unsw_nb15": Unsw_nb15(),
    # "cic_ids_2017": Cic_ids_2017(),
    # "bccc_cic_ids2017": Bccc_cic_ids2017(),
    # "botNetIot": BotNetIot()
}

models = {
    # "GaussianNB": GaussianNB(),
    #  "RandomForest": RandomForestClassifier(max_depth=10, random_state=100),
    #  "AdaBoost": AdaBoostClassifier(),
    #  "LogisticRegression": LogisticRegression(),
    #  "DecisionTree": DecisionTreeClassifier(criterion="gini", random_state=100, max_depth=10, min_samples_leaf=5),
    # "KNN": KNeighborsClassifier(n_neighbors=5)
}

def mean_std(arr):
    return np.mean(arr), np.std(arr)

for name_dataset, dataset in datasets.items():
    print(f"\n######## Dataset {name_dataset} ########")

    X = dataset.features
    y = dataset.labels

    # Normalize features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    for name_model, model_class in models.items():
        print(f"\n======== MODEL: {name_model} on DATASET: {name_dataset} ========")

        acc_list = []
        precision_list = []
        recall_list = []
        f1_list = []
        roc_auc_list = []
        train_time_list = []
        test_time_list = []
        mcc_list = []
        conf_matrices = []

        for run in range(n_runs):
            print(f"Run {run + 1}/{n_runs}")

            model = model_class

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size)

            # --- Training ---
            start_train = time()
            model.fit(X_train, y_train)
            end_train = time()
            train_time = end_train - start_train
            train_time_list.append(train_time)

            # --- Testing ---
            start_test = time()
            y_pred = model.predict(X_test)
            end_test = time()
            test_time = end_test - start_test
            test_time_list.append(test_time)

            # --- Metrics ---
            acc_list.append(round(accuracy_score(y_test, y_pred), 4))
            precision_list.append(round(precision_score(y_test, y_pred, average='weighted', zero_division=0), 4))
            recall_list.append(round(recall_score(y_test, y_pred, average='weighted', zero_division=0), 4))
            f1_list.append(round(f1_score(y_test, y_pred, average='weighted', zero_division=0), 4))
            roc_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]) if hasattr(model, "predict_proba") else 0.0
            roc_auc_list.append(round(roc_auc, 4))

            # --- MCC ---
            mcc_value = matthews_corrcoef(y_test, y_pred)
            mcc_list.append(round(mcc_value, 4))

            # --- Confusion Matrix ---
            cm = confusion_matrix(y_test, y_pred)
            conf_matrices.append(cm)

        # === Estatísticas ===
        acc_mean, acc_std = mean_std(acc_list)
        prec_mean, prec_std = mean_std(precision_list)
        recall_mean, recall_std = mean_std(recall_list)
        f1_mean, f1_std = mean_std(f1_list)
        roc_auc_mean, roc_auc_std = mean_std(roc_auc_list)
        mcc_mean, mcc_std = mean_std(mcc_list)
        train_mean, train_std = mean_std(train_time_list)
        test_mean, test_std = mean_std(test_time_list)

        print(f"MCC médio: {mcc_mean:.4f} ± {mcc_std:.4f}")
        print(f"Matriz de confusão (último run):\n{conf_matrices[-1]}")

        # Save the results
        results_text = f"""
======== {name_model} on {name_dataset} ========
Runs: {n_runs}

Accuracy List: {acc_list}
Precision List: {precision_list}
Recall List: {recall_list}
F1 Score List: {f1_list}
ROC AUC List: {roc_auc_list}

Accuracy: {acc_mean*100:.2f}% ± {acc_std*100:.2f}%
Precision: {prec_mean*100:.2f}% ± {prec_std*100:.2f}%
Recall: {recall_mean*100:.2f}% ± {recall_std*100:.2f}%
F1 Score: {f1_mean*100:.2f}% ± {f1_std*100:.2f}%
ROC AUC: {roc_auc_mean*100:.2f}% ± {roc_auc_std*100:.2f}%

Train Time: {train_mean:.4f}s ± {train_std:.4f}s
Test Time: {test_mean:.4f}s ± {test_std:.4f}s
========================================================
"""
        filename = f"{name_model}_{name_dataset}_results.txt"
        with open(filename, "w") as f:
            f.write(results_text)

        print(f"Results saved to {filename}")
