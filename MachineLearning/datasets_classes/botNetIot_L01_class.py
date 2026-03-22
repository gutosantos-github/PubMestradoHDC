from dataset.dataset import Dataset
import pandas as pd
import os
from sklearn.preprocessing import StandardScaler


class BotNetIot(Dataset):
    """Dataset normalizado com StandardScaler"""

    name = "botnetiot"
    categorical_features = []
    numeric_features = ['hh_l0.1_mean',
                        'hh_l0.1_std',
                        'hh_l0.1_covariance',
                        'hh_l0.1_pcc',
                        'hh_jit_l0.1_variance',
                        'hphp_l0.1_weight',
                        'hphp_l0.1_radius',
                        'hphp_l0.1_pcc']

    def __init__(self):
        # base_dir = "/mnt/sdb4/new_binHD++/binhd_iterative_fit/dataset_botNeTIoT-L01"
        # base_dir = "/dataset_botNeTIoT-L01"
        # # Nome da coluna de rótulo (última coluna do dataset)
        # self.target_col = "label"  # Defina explicitamente o nome da coluna de destino
        #
        # # Verifica se todos os arquivos existem
        # df = pd.read_csv(os.path.join(base_dir, "botNeTIoT-L01.csv"))
        # file_path = os.path.join(base_dir, f"botNeTIoT-L01.csv")
        # if not os.path.exists(file_path):
        #     raise FileNotFoundError(f"Arquivo não encontrado: {file_path}")
        # print(f"Shape: {df.shape}")

        script_dir = os.path.dirname(os.path.abspath(__file__))

        base_dir = os.path.join(script_dir, "..", "dataset_files_csv", "dataset_botNeTIoT-L01")
        base_dir = os.path.abspath(base_dir)  # Normaliza o caminho

        self.target_col = "label"

        file_path = os.path.join(base_dir, "botNeTIoT-L01.csv")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Arquivo não encontrado: {file_path}")

        df = pd.read_csv(file_path)


        # Separar os dados e o label
        print(f"Shape: {df.shape}")
        features = df.iloc[:, :-1]  # Todas as colunas exceto a última
        labels = df.iloc[:, -1]  # Última coluna

        # Normalizar as features MinMaxScaler
        scaler = StandardScaler()
        features_normalized = scaler.fit_transform(features)

        # Reconstruir o dataset com os labels
        df = pd.DataFrame(features_normalized, columns=features.columns)

        df[self.target_col] = labels.values

        # Define atributos da classe
        self.features = df.iloc[:, :-1] #retorna as features sem label
        self.targets = df[[self.target_col]] #retorna o label
        self.num_features = self.features.shape[1]

        # print(df.memory_usage(deep=True).sum() / (1024 ** 2), "MB")
        self.gen_class_ids()




