import os
import torch
import numpy as np
from time import time
from datetime import datetime
import pandas as pd

from odhd_classifier import ODHD
from datasets_classes.bccc_cic_ids2017_class import Bccc_cic_ids2017
from datasets_classes.unsw_nb15_class import Unsw_nb15
from datasets_classes.nsl_kdd_class import Nslkdd
from datasets_classes.cic_ids_2017_class import Cic_ids_2017
from datasets_classes.ids_class_malicious import IntrusionDetection
from datasets_classes.botNetIot_L01_class import BotNetIot

#CodeCarbon
from codecarbon import EmissionsTracker
import warnings
warnings.filterwarnings("ignore")

# Create emissions folder if it doesn't exist
if not os.path.exists("emissions"):
    os.makedirs("emissions")

datasets = {
    "malicious": IntrusionDetection(),
    "nsl_kdd": Nslkdd(),
    "unsw_nb15": Unsw_nb15(),
    "bccc_cic_ids2017": Bccc_cic_ids2017(),
    "cic_ids_2017": Cic_ids_2017(),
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

    # Dados
    X = dataset.features.to_numpy(dtype=np.float32)
    y = dataset.targets.to_numpy(dtype=np.int64).reshape(-1)

    # One-Class split (IDS correto)
    X_train = X[y == 0]     # SOMENTE normal
    X_test = X             # tudo
    y_test = y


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
            # train_times.append(time() - start_train)

            # -------------------------------
            # Inference
            # -------------------------------
            start_test = time()
            y_pred, scores = model.predict(X_test)
            # test_times.append(time() - start_test)

            # -------------------------------
            # Metrics
            # -------------------------------
            y_pred_t = torch.tensor(y_pred, device=device)
            y_test_t = torch.tensor(y_test, device=device)


        #Stop CodeCarbon Treking
        emissions = tracker.stop()

        # sleep(1)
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

        output_dir = "metrics"
        os.makedirs(output_dir, exist_ok=True)

        filename = f"{dataset_name}_{model_name}_{date_str}_carboN_results.txt"
        file_path = os.path.join(output_dir, filename)
        
        with open(file_path, "w") as file:
            file.write(results_text)

        print(f"Results saved to {file_path}")
