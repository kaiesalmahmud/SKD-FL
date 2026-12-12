"""SKD-FL: Adaptive Semi-Supervised Federated Learning with Selective Knowledge Distillation.

Sub-modules
-----------
data_utils       Dataset loading (MNIST, EMNIST/FEMNIST, CIFAR-10/100) and private/public splits.
neural_networks  Heterogeneous client CNNs and pre-training helpers.
utility          Plotting helpers.
algorithms       FedMD baseline (SFD) and the Selective Knowledge Distillation variants.
paths            Repository-root aware path resolution.
"""
