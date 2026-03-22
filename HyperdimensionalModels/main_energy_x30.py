"""
codecarbon metrics
"""
import torch
import torchmetrics
from sklearn.model_selection import train_test_split

#Datasets
from datasets_classes.nsl_kdd_class import Nslkdd
from datasets_classes.unsw_nb15_class import Unsw_nb15
from datasets_classes.cic_ids_2017_class import Cic_ids_2017
from datasets_classes.bccc_cic_ids2017_class import Bccc_cic_ids2017
from datasets_classes.botNetIot_L01_class import BotNetIot
from datasets_classes.ids_class_malicious import IntrusionDetection

#Classifiers
#from classifier.classifier import IntrusionHD
from classifier.hd_models_classifiers import NeuralHD, OnlineHD, AdaptHD, DistHD, CompHD, BinHD

from torch.utils.data import DataLoader
from binhd.datasets import BaseDataset
from datetime import datetime
from time import time, sleep
import numpy as np
import pandas as pd
import os

#CodeCarbon
from codecarbon import EmissionsTracker
import warnings
warnings.filterwarnings("ignore")

# Create emissions folder if it doesn't exist
if not os.path.exists("emissions"):
    os.makedirs("emissions")

# Use the GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using {} device".format(device))

datasets = {
    # "malicious": IntrusionDetection(),
    # "nsl_kdd": Nslkdd(),
    # "unsw_nb15": Unsw_nb15(),
    # "bccc_cic_ids2017": Bccc_cic_ids2017(),
    # "cic_ids_2017": Cic_ids_2017(),
    "botNetIot": BotNetIot()
}

models = {
    #"IntrusionHD": IntrusionHD,
    # "BinHD": BinHD,
    "AdaptHD": AdaptHD,
    "DistHD": DistHD,
    "NeuralHD": NeuralHD,
    "OnlineHD": OnlineHD,
    # "CompHD": CompHD
}

dimension = 1000
batch_size = 1000
test_size = 0.3
n_runs = 30

date_str = datetime.now().strftime("%d%m%Y_%H%M%S")

for dataset_name, dataset in datasets.items():

    X = torch.tensor(dataset.features.values, dtype=torch.float32, device=device)
    # X = torch.tensor(dataset.features.values, dtype=torch.int32, device=device)
    y = torch.tensor(dataset.labels, device=device)

    for model_name, model_class in models.items():
        print(f"\n=== Running {model_name} on {dataset_name} ===")

        #Codecarbon Start Treking
        tracker = EmissionsTracker(log_level="error",
                                   project_name=f"{model_name}_{dataset_name}_experiment",
                                   output_dir="emissions",
                                   pue=1.59)
        tracker.start()
        run_id = str(tracker.run_id)
        print(f"run_id: {run_id}")

        for run in range(n_runs):
            print(f"Run {run + 1}/{n_runs}")

            dim = dimension

            if model_name == "CompHD":
                dim = 1024

            model = model_class(dataset.num_features, dim, dataset.num_classes).to(device)

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=0)

            train_loader = DataLoader(BaseDataset(X_train, y_train), batch_size=batch_size)
            test_loader = DataLoader(BaseDataset(X_test, y_test), batch_size=batch_size)

            # Training
            model.fit(train_loader)

            # Testing
            for samples, labels in test_loader:
                samples = samples.to(device)
                labels = labels.to(device)

                #if hasattr(model.encoder, "forward_bin") and  isinstance(model, IntrusionHD):
                    #encoded = model.encoder.forward_bin(samples)
                    #predictions = model.predict(encoded).to(device)
                #else:
                predictions = model.predict(samples)

        #Stop CodeCarbon Treking
        emissions = tracker.stop()

        sleep(1)
        df = pd.read_csv("emissions/emissions.csv")

        df["run_id"] = df["run_id"].astype(str)
        run_data = df[df["run_id"] == run_id]
        if run_data.empty:
            print("No data for run_id.")
            cpu_energy_kwh = 0.0
            gpu_energy_kwh = 0.0
            energy_consumed_kwh = 0.0
        else:
            energy_consumed_kwh = run_data["energy_consumed"].sum()
            cpu_energy_kwh = run_data["cpu_energy"].sum()
            gpu_energy_kwh = run_data["gpu_energy"].sum()

        # epochs = model.config["epochs"]
                # Prepare result text
        results_text = f"""
======== {model_name} on {dataset_name} ========
HDC Model name: {model_name}
Dataset name: {dataset_name}
Runs: {n_runs}
Using: {device}

Total CPU Energy (Cumulative energy consumed by CPU(s)): {cpu_energy_kwh:.6f} KWh
Total GPU Energy (Cumulative energy consumed by GPU(s)): {gpu_energy_kwh:.6f} KWh
Total Energy Consumed (CPU + GPU + RAM): {energy_consumed_kwh:.6f} kWh

Total CO₂ emissions: {emissions:.6f} kg
========================================================
"""
        print(results_text)

        output_dir = "metrics/energy"
        os.makedirs(output_dir, exist_ok=True)

        filename = f"{dataset_name}_{model_name}_{date_str}_carboN_results.txt"
        file_path = os.path.join(output_dir, filename)
        
        with open(file_path, "w") as file:
            file.write(results_text)

        print(f"Results saved to {file_path}")
