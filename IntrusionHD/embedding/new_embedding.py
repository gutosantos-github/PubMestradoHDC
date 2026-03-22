import torch
import torch.nn as nn
from torchhd import embeddings
from torchhd.tensors.bsc import BSCTensor

#Versão original utilizada com IntrusionHD_30SET_v1
# class RandomProjectionEncoder(nn.Module):
class SinusoidProjectionEncoder(nn.Module):
    r"""
    In the sinusoidal encoder, the weight projection matrix W is initialized with values from a Gaussian distribution
    with a mean of 0 and a standard deviation of 1, while the bias shift vector is sampled from a uniform distribution
    in the interval [0,2π].
    """
    # in_features: Dimensionality of the input data
    # out_features: Desired output dimensionality (projected space)
    def __init__(self, in_features, out_features, device=None):
        # The main method is called only in the initialization where random weight and bias are set
        super(SinusoidProjectionEncoder, self).__init__()
        self.device = torch.device(device if device is not None else "cuda" if torch.cuda.is_available() else "cpu")

        # Sinusoidal Random Fourier Projection (RFF) - weight matrix and bias are generated from here
        self.projection = embeddings.Sinusoid(in_features, out_features)
        self.to(self.device)

    def forward(self, x):
        r""" Convert the input tensor to the correct device and float32 type. Applies the sinusoidal projection and
        finally, returns continuous values (not binarized)"""
        x = x.to(self.device).to(torch.float32)
        return self.projection(x)

    def forward_bin(self, x):
        r""" Binary output using thresholding
        This method is used in hyperdimensional encoders and aims to transform a continuous input vector into a binary
        hyperdimensional vector in BSCTensor (Binary Spatter Code) format, used by the TorchHD library.
        The result proj is a continuous vector (with positive and negative values) and hyperdimensional.
        Ensures that values are in the 8-bit integer type — ideal for memory efficiency.
        Encapsulates the binary vector in a BSCTensor, which is the official binary format of TorchHD.
        This allows direct use with operations such as: bind, bundle, cleanup, cosine_similarity, etc.

        x - input instancies features
        """
        # Ensures that the data is on the same device as the model (CPU or GPU).
        # Converts x to float32, which is the expected type for continuous calculations.
        x = x.to(self.device).to(torch.float32)
        sample_hv = self.projection(x)
        return BSCTensor(torch.where(sample_hv > 0, 1, 0).to(torch.int8)) #Applies thresholding binarization (0 or 1)
