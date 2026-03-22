import os
import torch
import numpy as np
from time import time
from datetime import datetime

from odhd_classifier import ODHD
from datasets_classes.bccc_cic_ids2017_class import Bccc_cic_ids2017
from datasets_classes.unsw_nb15_class import Unsw_nb15
from datasets_classes.nsl_kdd_class import Nslkdd
from datasets_classes.cic_ids_2017_class import Cic_ids_2017
from datasets_classes.ids_class_malicious import IntrusionDetection
from datasets_classes.botNetIot_L01_class import BotNetIot

import torchmetrics
from torchmetrics.classification import MatthewsCorrCoef
from sklearn.metrics import roc_auc_score, average_precision_score

datasets = {
    "malicious": IntrusionDetection(),
    "nsl_kdd": Nslkdd(),
    # "unsw_nb15": Unsw_nb15(),
    # "bccc_cic_ids2017": Bccc_cic_ids2017(),
    # "cic_ids_2017": Cic_ids_2017(),
    # "botNetIot": BotNetIot()
}

models = {
    "ODHD": ODHD,
}

dimension = 1000
n_runs = 30
alpha = 1.0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
date_str = datetime.now().strftime("%d%m%Y_%H%M%S")

for dataset_name, dataset in datasets.items():

    print(f"\n================ Dataset: {dataset_name} =================")

    X = dataset.features.to_numpy(dtype=np.float32)
    y = dataset.targets.to_numpy(dtype=np.int64).reshape(-1)

    X_train = X[y == 0]     # SOMENTE normal
    X_test = X             # tudo
    y_test = y

    for model_name, model_class in models.items():

        print(f"\n=== Running {model_name} on {dataset_name} ===")

        acc_list, prec_list, recall_list = [], [], []
        # f1_list, roc_list, ap_list = [], [], []
        f1_list, roc_list = [], []
        train_times, test_times = [], []

        for run in range(n_runs):

            print(f"Run {run + 1}/{n_runs}")

            model = model_class(
                input_dim=X.shape[1],
                hv_dim=dimension,
                device=device
            )

            # -------------------------------
            # Training
            # -------------------------------
            start_train = time()
            model.fit(X_train)
            model.compute_threshold(X_train, alpha=alpha)
            train_times.append(time() - start_train)

            # -------------------------------
            # Inference
            # -------------------------------
            start_test = time()
            y_pred, scores = model.predict(X_test)
            test_times.append(time() - start_test)

            # -------------------------------
            # Metrics
            # -------------------------------
            y_pred_t = torch.tensor(y_pred, device=device)
            y_test_t = torch.tensor(y_test, device=device)

            accuracy = torchmetrics.Accuracy(task="binary").to(device)
            precision = torchmetrics.Precision(task="binary").to(device)
            recall = torchmetrics.Recall(task="binary").to(device)
            f1 = torchmetrics.F1Score(task="binary").to(device)
            mcc = MatthewsCorrCoef(task="binary").to(device)

            accuracy.update(y_pred_t, y_test_t)
            precision.update(y_pred_t, y_test_t)
            recall.update(y_pred_t, y_test_t)
            f1.update(y_pred_t, y_test_t)
            mcc.update(y_pred_t, y_test_t)

            acc_list.append(accuracy.compute().item())
            prec_list.append(precision.compute().item())
            recall_list.append(recall.compute().item())
            f1_list.append(f1.compute().item())

            # Score-based metrics (ODHD)
            roc_list.append(roc_auc_score(y_test, -scores))
            # ap_list.append(average_precision_score(y_test, -scores))

        def mean_std(x):
            return np.mean(x), np.std(x)

        acc_mean, acc_std = mean_std(acc_list)
        prec_mean, prec_std = mean_std(prec_list)
        recall_mean, recall_std = mean_std(recall_list)
        f1_mean, f1_std = mean_std(f1_list)
        roc_mean, roc_std = mean_std(roc_list)
        # ap_mean, ap_std = mean_std(ap_list)
        train_mean, train_std = mean_std(train_times)
        test_mean, test_std = mean_std(test_times)

        results_text = f"""
======== {model_name} on {dataset_name} ========
HDC Model name: {model_name}
Dataset name: {dataset_name}
Runs: {n_runs}
Using: {device}
HV Dimension: {dimension}

Accuracy List: {acc_list}
Precision List: {prec_list}
Recall List: {recall_list}
F1 Score List: {f1_list}
ROC AUC List: {roc_list}

Accuracy: {acc_mean * 100:.2f}% ± {acc_std * 100:.2f}%
Precision: {prec_mean * 100:.2f}% ± {prec_std * 100:.2f}%
Recall: {recall_mean * 100:.2f}% ± {recall_std * 100:.2f}%
F1 Score: {f1_mean * 100:.2f}% ± {f1_std * 100:.2f}%
ROC AUC: {roc_mean * 100:.2f}% ± {roc_std * 100:.2f}%

Train Time: {train_mean:.4f}s ± {train_std:.4f}s
Test Time: {test_mean:.4f}s ± {test_std:.4f}s
========================================================
"""

        print(results_text)

        output_dir = "metrics"
        os.makedirs(output_dir, exist_ok=True)

        filename = f"{dataset_name}_{model_name}_{date_str}_results.txt"
        file_path = os.path.join(output_dir, filename)

        with open(file_path, "w") as f:
            f.write(results_text)

        print(f"Results saved to {file_path}")
