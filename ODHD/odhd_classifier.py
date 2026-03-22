import torch
import numpy as np

def cosine_similarity(a, b, eps=1e-8):
    return torch.dot(a, b) / (torch.norm(a) * torch.norm(b) + eps)


class ODHD:
    def __init__(self, input_dim, hv_dim=1000, device=None):
        self.input_dim = input_dim
        self.hv_dim = hv_dim
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Random projection (Seed HVs)
        self.proj = torch.randn(input_dim, hv_dim, device=self.device)

        self.H_oc = torch.zeros(hv_dim, device=self.device)
        self.threshold = None

    # Encoding 
    def encode(self, X):
        X = torch.tensor(X, dtype=torch.float32, device=self.device)
        HV = torch.sign(X @ self.proj)
        HV[HV == 0] = 1
        return HV
    # def encode(self, X, batch_size=4096):
    #     X = torch.as_tensor(X, device=self.device)
    #     n = X.shape[0]

    #     HVs = []

    #     for i in range(0, n, batch_size):
    #         xb = X[i:i + batch_size]              # [B, input_dim]
    #         hvb = torch.sign(xb @ self.proj)       # [B, hv_dim]
    #         HVs.append(hvb)

    #     return torch.cat(HVs, dim=0)


    # Training
    def fit(self, X_train):
        HVs = self.encode(X_train)
        self.H_oc = HVs.sum(dim=0)
        self.H_oc = torch.sign(self.H_oc)
    # def fit(self, X_train, batch_size=4096):
    #     X = torch.as_tensor(X_train, device=self.device)
    #     n = X.shape[0]

    #     proto = torch.zeros(self.hv_dim, device=self.device)

    #     for i in range(0, n, batch_size):
    #         xb = X[i:i + batch_size]
    #         hvb = torch.sign(xb @ self.proj)
    #         proto += hvb.sum(dim=0)

    #     self.prototype = torch.sign(proto)


    # Threshold 
    def compute_threshold(self, X_train, alpha=1.0):
        HVs = self.encode(X_train)
        sims = torch.tensor([
            cosine_similarity(self.H_oc, hv) for hv in HVs
        ])
        self.threshold = sims.mean() - alpha * sims.std()
    # def compute_threshold(self, X, alpha=0.95, batch_size=4096):
    #     scores = []

    #     X = torch.as_tensor(X, device=self.device)

    #     for i in range(0, X.shape[0], batch_size):
    #         xb = X[i:i + batch_size]
    #         hvb = torch.sign(xb @ self.proj)
    #         s = torch.sum(hvb * self.prototype, dim=1)
    #         scores.append(s)

    #     scores = torch.cat(scores)
    #     self.threshold = torch.quantile(scores, alpha)


    # Predict
    def predict(self, X):
        HVs = self.encode(X)
        scores = torch.tensor([
            cosine_similarity(self.H_oc, hv) for hv in HVs
        ])

        # 1 = anomaly, 0 = normal
        preds = (scores < self.threshold).long()
        return preds.cpu().numpy(), scores.cpu().numpy()
    # def predict(self, X, batch_size=4096):
    #     X = torch.as_tensor(X, device=self.device)

    #     scores_list = []
    #     preds_list = []

    #     with torch.no_grad():
    #         for i in range(0, X.shape[0], batch_size):
    #             xb = X[i:i + batch_size]               # [B, input_dim]
    #             hvb = torch.sign(xb @ self.proj)       # [B, hv_dim]

    #             scores = torch.sum(hvb * self.prototype, dim=1)
    #             preds = scores >= self.threshold

    #             scores_list.append(scores.cpu())
    #             preds_list.append(preds.cpu())

    #     scores = torch.cat(scores_list)
    #     y_pred = torch.cat(preds_list)

    #     return y_pred.numpy(), scores.numpy()

