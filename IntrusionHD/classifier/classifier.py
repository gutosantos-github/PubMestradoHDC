import math
import torch
from torch import nn, Tensor
from tqdm import trange
from embedding.new_embedding import SinusoidProjectionEncoder

""" Refactored in 10FEV2026"""

class IntrusionHD(nn.Module):
    r"""
        self.classes_hv - stores the final binary hypervector that represents each class in the hyperdimensional space.
                        represent the signature (id) of each final class - initially without knowledge [True, False]
        self.classes_counter - is an integer accumulator that stores the evidence observed during training.
                        form the Associative Memory responsible for incremental learning
        OBS: self.classes_hv is obtained by applying the majority vote to self.classes_counter
        self.encoder -  Converts input samples to hypervectors using fixed sinusoidal projection
                        The encoder is applied only to the input samples (x), not to the class vectors.
        self.n_regen_dims - Precompute regen dims count
    """
    def __init__(
        self,
        n_features: int,
        n_dimensions: int,
        n_classes: int,
        epochs: int = 0,
        regen_freq: int = 5,
        regen_rate: float = 0.05,
        device: torch.device = None,
    ):
        super().__init__()
        self.config = dict(
            n_features=n_features,
            n_dimensions=n_dimensions,
            n_classes=n_classes,
            epochs=epochs,
            regen_freq=regen_freq,
            regen_rate=regen_rate
        )
        self.device = torch.device(
            device if device is not None else "cuda:0" if torch.cuda.is_available() else "cpu"
        )

        size = (n_classes, n_dimensions) #size_matrix = (#classes x #dimension)
        # Base random vectors (seed vectors) form the Associative Memory
        self.classes_hv = torch.randint(0, 2, size=size, dtype=torch.bool, device=self.device)
        self.classes_counter = torch.zeros(size, device=self.device, dtype=torch.int32)
        self.encoder = SinusoidProjectionEncoder(n_features, n_dimensions, device=self.device)
        self.n_regen_dims = math.ceil(regen_rate * n_dimensions)


    def fit(self, train_loader):
        r"""
            Args:
                classes_counter:
                samples:
                target:
                encoded:
        """
        # Multi-pass accumulation to initialize class hypervectors
        # Explicit reset of associative memory before starting a new training
        self.classes_counter.zero_()

        for samples, target in train_loader:
            samples, target = samples.to(self.device), target.to(self.device)

            encoded = self.encoder.forward_bin(samples)
            signed = 2 * encoded - 1

            self.classes_counter.index_add_(0, target, signed.to(torch.int32))

         # Prototypes Generation of binary centroids and beginning of the adaptive phase
        self.update_class_hv_to_bin()

        for epoch in trange(self.config["epochs"], desc="adapt"):
            for samples, target in train_loader:
                samples, target = samples.to(self.device), target.to(self.device)

                encoded = self.encoder.forward_bin(samples)
                self.adapt(encoded, target)

            # Periodic structural regeneration based on the global variance of centroids after a complete epoch
            if (epoch + 1) % self.config["regen_freq"] == 0:
                self.regenerate_dimensions()

    def adapt(self, encoded: Tensor, target: Tensor) -> None:
        r"""
            The adapt() method performs adaptive learning after the initial formation of the class hypervectors.
            It only corrects classification errors, adjusting the class hypervectors to:
                - Approach the correct class of the sample (strengthen the prototype of the correct class),
                - Remove the incorrectly predicted class (penalize the wrong prototype)
            Args:
                target - is the vector with the true classes (real labels).
                pred - is the vector with the classes predicted by the model.
                is_wrong will contain True for each position where the prediction was wrong.
                target_wrong - Select only the true classes of the misclassified samples, approximating the hypervector of the sample
                pred_wrong - Select only the classes that the model predicted incorrectly, moving the hypervector away from the sample
        """
        pred = self.predict_class(encoded)
        is_wrong = target != pred #Boolean vector that identify misclassified instances
        if is_wrong.sum() == 0:
            return

        # Select only incorrect samples (error correction), and convert them to {-1, +1} for counter update (error-correction).
        encoded_wrong = 2 * encoded[is_wrong] - 1 #Bipolar representation for correction
        target_wrong = target[is_wrong] #Select only the true classes of the misclassified samples.
        pred_wrong = pred[is_wrong] #Select only the misclassified classes of model prediction

        # During training, self.classes_hv are updated in self.classes_counter (or through incremental bundling/accumulation).
        # Add +encoded_wrong to the counter of the correct class (target_wrong).
        self.classes_counter.index_add_(0, target_wrong, encoded_wrong.to(torch.int32), alpha=1)
        # Add -encoded_wrong to the counter of the predicted class (pred_wrong) — this weakens the incorrect representation.
        self.classes_counter.index_add_(0, pred_wrong, encoded_wrong.to(torch.int32), alpha=-1)

        # Re-binarize classes_hv (threshold) to reflect the changes.
        self.update_class_hv_to_bin()

    def regenerate_dimensions(self): #refactored
        r"""
            Reset least-informative dimensions in projection. Selects the lowest variance dimensions
            Prunning/ dimension selection - This is not only is prunning but also adaptative recycling
            Args:
                scores_counter: Counter that Computes variance per dimension
                regen_indices: topk chosen indices for regenaration
        """

        # Calculation of Variance by Dimension
        scores_counter = torch.var(self.classes_counter.float(), dim=0) #Computing variance per dimension
        # returns indices of the smallest variances, that is, the least informative ones.
        regen_indices = torch.topk(scores_counter, self.n_regen_dims, largest=False).indices

        # Reset counters for only the columns of least-informative dims and of all classes' lines
        self.classes_counter[:, regen_indices] = 0

        # Reassign random weights - follow normal distribution (Gaussian) random values for selected dimensions's
        # indices - create new one insted of modifying the old one
        self.encoder.projection.weight.data[regen_indices, :] = torch.randn_like(
            self.encoder.projection.weight.data[regen_indices, :]
        )

        # Assign new random bias values to the projection matrix following an uniform distribution between 0 and 2pi
        self.encoder.projection.bias.data[:, regen_indices] = torch.empty_like(
            self.encoder.projection.bias.data[:, regen_indices]
        ).uniform_(0, 2 * math.pi)

    def update_class_hv_to_bin(self) -> None:
        r"""
            Update from class_counters to binary.
            Convert the integer class_counter back to a binary hypervectors
        """
        self.classes_hv = self.classes_counter >= 0

    def compute_threshold_per_class(self, samples_per_class: Tensor, class_idx: int) -> Tensor:
        r"""
            threshold limit specific calculation per class
            Args:
                prototype_hv_class: hypervector prototype of each class
                hamming_dists: At once hamming distancess per sample (Tensor) from each hypervector prototype
                threshold_value: distance similarity calculation for each class prototype (because binary domain)
        """
        HV_encoding = self.encoder.forward_bin(samples_per_class)
        prototype_hv_class = self.classes_hv[class_idx]

        hamming_dists = (HV_encoding.bool() ^ prototype_hv_class.unsqueeze(0)).sum(dim=1).float()

        threshold_value = hamming_dists.mean() + 2.0 * hamming_dists.std()

        #each class threshold calculation - ODHD
        # And we deploy a threshold estimation strategy according to
        return threshold_value

    def predict_class(self, encoded: Tensor) -> Tensor:
        r"""
            Used ONLY DURING TRAINING (adapt) Returns the closest class (winning class - 0 or 1)
            # returns the most similar class that is closest/similar to the sample
            Args:
                bit_comparing: It is a bit-by-bit map of the differences between the sample and each class
                dists_hm_bits: This is the Hamming distance between each sample and each class.
                closest_class: selects the class whose prototype is CLOSEST (most similar) to the sample hypervector, that is, with the minor hm distance
        """
        bit_comparing = encoded.bool().unsqueeze(1) ^ self.classes_hv.unsqueeze(0)
        dists_hm_bits = bit_comparing.sum(dim=-1)
        closest_class = torch.argmin(dists_hm_bits, dim=1)

        return closest_class

    def predict(self, encoded: Tensor):
        """
            Inference with comparison to the two thresholds.
            In case of a tie or none passing, return the class
            with the smallest Hamming distance.
        """

        bit_comparing = encoded.bool().unsqueeze(1) ^ self.classes_hv.unsqueeze(0)
        dists_hm_bits = bit_comparing.sum(dim=-1).float()  # shape [N, 2]

        dist_to_class0 = dists_hm_bits[:, 0] 
        dist_to_class1 = dists_hm_bits[:, 1]

        th0, th1 = self.TH[0], self.TH[1]

        hv_query_to_normal = dist_to_class0 < th0 
        hv_query_to_anomaly = dist_to_class1 < th1
        outputs = []


        for hv_query in range(encoded.size(0)):
            print(f"hv_query_to_normal: {hv_query_to_normal[hv_query]}")
            print(f"hv_query_to_anomaly: {hv_query_to_anomaly[hv_query]}")
            if hv_query_to_normal[hv_query] ^ hv_query_to_anomaly[hv_query]: #XOR
                if hv_query_to_normal[hv_query]:
                    outputs.append("NORMAL")
                else:
                    outputs.append("ANOMALY")

            # tie
            else:
                # returns the class with the smallest distance
                print(f"dist_to_class0[hv_query]: {dist_to_class0[hv_query]}")
                print(f"dist_to_class1[hv_query]: {dist_to_class1[hv_query]}")
                if dist_to_class0[hv_query] <= dist_to_class1[hv_query]:
                    outputs.append("NORMAL")
                else:
                    outputs.append("ANOMALY")

        return outputs






