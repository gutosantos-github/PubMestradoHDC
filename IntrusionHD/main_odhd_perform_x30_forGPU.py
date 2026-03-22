"""
Sklearn metrics and time
"""
import torch
import torchmetrics
from sklearn.model_selection import train_test_split

from datasets_classes.nsl_kdd_class import Nslkdd
from datasets_classes.unsw_nb15_class import Unsw_nb15
from datasets_classes.cic_ids_2017_class import Cic_ids_2017
from datasets_classes.bccc_cic_ids2017_class import Bccc_cic_ids2017
from datasets_classes.botNetIot_L01_class import BotNetIot
from datasets_classes.ids_class_malicious import IntrusionDetection

from classifier.classifier import IntrusionHD
from torch.utils.data import DataLoader
from binhd.datasets import BaseDataset
from time import time
from datetime import datetime
import numpy as np
import os
import gc

# Use the GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using {} device".format(device))

print("Torch version:", torch.__version__)
# print("TorchMetrics version:", torchmetrics.__version__)

datasets = {
    # "malicious": IntrusionDetection(),
    # "nsl_kdd": Nslkdd(),
    # "unsw_nb15": Unsw_nb15(),
    # "bccc_cic_ids2017": Bccc_cic_ids2017(),
    # "cic_ids_2017": Cic_ids_2017(),
    "botNetIot": BotNetIot()
}

models = {
    "IntrusionHD": IntrusionHD,
}

dimension = 1000
batch_size = 10000
test_size = 0.3
n_runs = 10

date_str = datetime.now().strftime("%d%m%Y_%H%M%S")

for dataset_name, dataset in datasets.items():
    dtype = torch.float32
    #X = torch.tensor(dataset.features.values, dtype=dtype, device=device)
    #y = torch.tensor(dataset.labels, device=device)

    X_np = dataset.features.values
    y_np = dataset.labels.values

    for model_name, model_class in models.items():
        print(f"\n=== Running {model_name} on {dataset_name} ===")

        acc_list = []
        prec_list = []
        recall_list = []
        f1_list = []
        roc_list = []
        train_times = []
        test_times = []

        for run in range(n_runs):
            print(f"Run {run + 1}/{n_runs}")

            model = model_class(dataset.num_features, dimension, dataset.num_classes).to(device)

            #X_train, X_test, y_train, y_test = train_test_split(
            #    X, y,
            #    test_size=test_size,
            #    random_state=0,
            #    stratify=y
            #)

            X_train, X_test, y_train, y_test = train_test_split(
                X_np,
                y_np,
                test_size=test_size,
                random_state=0,
                stratify=y_np
            )

            # X_train = torch.tensor(X_train, dtype=dtype, device=device)
            # X_test  = torch.tensor(X_test, dtype=dtype, device=device)
            # y_train = torch.tensor(y_train, device=device)
            # y_test  = torch.tensor(y_test, device=device)
            X_train = torch.tensor(X_train, dtype=dtype)
            X_test  = torch.tensor(X_test, dtype=dtype)
            y_train = torch.tensor(y_train)
            y_test  = torch.tensor(y_test)

            # Split the data while maintaining the same class proportions in each subset.

            train_loader = DataLoader(BaseDataset(X_train, y_train), batch_size=batch_size)
            test_loader = DataLoader(BaseDataset(X_test, y_test), batch_size=batch_size)

            # Default Metrics
            accuracy = torchmetrics.Accuracy(task="binary", num_classes=dataset.num_classes).to(device)
            precision = torchmetrics.Precision(task="binary", num_classes=dataset.num_classes).to(device)
            recall = torchmetrics.Recall(task="binary", num_classes=dataset.num_classes).to(device)
            f1 = torchmetrics.F1Score(task="binary", num_classes=dataset.num_classes).to(device)
            roc_curve = torchmetrics.AUROC(task="binary", num_classes=dataset.num_classes).to(device)

            #################################################################
            # Training
            start_train = time()
            model.fit(train_loader)
            #################################################################

            # It starts Threshold Calculation
            model.TH = {}
            for class_idx in range(dataset.num_classes):
                samples_per_class = X_train[y_train == class_idx]

                # if samples_per_class.shape[0] == 0:
                #     raise ValueError(f"Class {class_idx} is not on trainning set")

                model.TH[class_idx] = model.compute_threshold_per_class(samples_per_class, class_idx)
            print("Thresholds values per Class:", model.TH)
            train_times.append(time() - start_train)

            #################################################################
            # Testing
            start_test = time()
            encoded_test = model.encoder.forward_bin(X_test)
            preds_str = model.predict(encoded_test)  # lista de strings

            # mapear para 0/1 (ajuste se seu dataset usa outra convenção)
            preds = torch.tensor([0 if p == "NORMAL" else 1 for p in preds_str], device=y_test.device)

            # garantir tipo e shape
            y_true = y_test.long()
            accuracy.update(preds, y_true)
            test_times.append(time() - start_test)

            accuracy.update(preds, y_true)
            precision.update(preds, y_true)
            recall.update(preds, y_true)
            f1.update(preds, y_true)
            roc_curve.update(preds, y_true)
            #################################################################

            acc_list.append(accuracy.compute().item())
            prec_list.append(precision.compute().item())
            recall_list.append(recall.compute().item())
            f1_list.append(f1.compute().item())
            roc_list.append(roc_curve.compute().item())

            # Reset metrics for next run
            accuracy.reset()
            precision.reset()
            recall.reset()
            f1.reset()
            roc_curve.reset()

            del model
            torch.cuda.empty_cache()
            gc.collect()

        # Compute statistics
        def mean_std(arr):
            return np.mean(arr), np.std(arr)

        acc_mean, acc_std = mean_std(acc_list)
        prec_mean, prec_std = mean_std(prec_list)
        recall_mean, recall_std = mean_std(recall_list)
        f1_mean, f1_std = mean_std(f1_list)
        roc_mean, roc_std = mean_std(roc_list)
        train_mean, train_std = mean_std(train_times)
        test_mean, test_std = mean_std(test_times)

        results_text = f"""
======== {model_name} on {dataset_name} ========
HDC Model name: {model_name}
Dataset name: {dataset_name}
Runs: {n_runs}
Using: {device}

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

        output_dir = "metrics/performance"
        os.makedirs(output_dir, exist_ok=True)

        filename = f"{dataset_name}_{model_name}_{date_str}_results.txt"
        file_path = os.path.join(output_dir, filename)

        with open(file_path, "w") as file:
            file.write(results_text)

        print(f"Results saved to {file_path}")

