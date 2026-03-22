from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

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

#CodeCarbon
from codecarbon import EmissionsTracker
import warnings
warnings.filterwarnings("ignore")

# Create emissions folder if it doesn't exist
if not os.path.exists("emissions"):
    os.makedirs("emissions")

test_size = 0.3
n_runs = 30

datasets = {
    "malicious": IntrusionDetection(),
    "nsl_kdd": Nslkdd(),
    "unsw_nb15": Unsw_nb15(),
    "cic_ids_2017": Cic_ids_2017(),
    "bccc_cic_ids2017": Bccc_cic_ids2017(),
    "botNetIot": BotNetIot()
}

models = {
    "GaussianNB": GaussianNB(),
     "RandomForest": RandomForestClassifier(max_depth=10, random_state=100),
     "AdaBoost": AdaBoostClassifier(),
     "LogisticRegression": LogisticRegression(),
     "DecisionTree": DecisionTreeClassifier(criterion="gini", random_state=100, max_depth=10, min_samples_leaf=5),
     "KNN": KNeighborsClassifier(n_neighbors=5)
}

for name_dataset, dataset in datasets.items():
    print(f"\n######## Dataset {name_dataset} ########")

    X = dataset.features
    y = dataset.labels

    # Normalize features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    for name_model, model_class in models.items():
        print(f"\n======== MODEL: {name_model} on DATASET: {name_dataset} ========")

        #Codecarbon Start Treking
        tracker = EmissionsTracker(log_level="error",
                                   project_name=f"{model_class}_{name_dataset}_experiment", 
                                   output_dir="emissions", 
                                   pue=1.59)
        tracker.start()
        run_id = str(tracker.run_id)
        print(f"run_id: {run_id}")

        for run in range(n_runs):
            print(f"Run {run + 1}/{n_runs}")

            model = model_class

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=0)

            # --- Training ---
            model.fit(X_train, y_train)

            # --- Testing ---
            y_pred = model.predict(X_test)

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

        results_text = f"""
======== {model_class} on {name_dataset} ========
Model name: {model_class}
Dataset name: {name_dataset}
Runs: {n_runs}

Total CPU Energy (Cumulative energy consumed by CPU(s)): {cpu_energy_kwh:.6f} KWh
Total GPU Energy (Cumulative energy consumed by GPU(s)): {gpu_energy_kwh:.6f} KWh
Total Energy Consumed (CPU + GPU + RAM): {energy_consumed_kwh:.6f} kWh

Total CO₂ emissions: {emissions:.6f} kg
========================================================
"""
        filename = f"{name_model}_{name_dataset}_C02results.txt"
        with open(filename, "w") as f:
            f.write(results_text)

        print(f"Results saved to {filename}")
