"""Model factory supporting MNIST MLP and CIFAR-10 ConvNet."""
import torch
from torch import nn
from .layers import Dropout
from .cifar_models import ConvNet, build_convnet


class MLP(nn.Module):
    def __init__(self, architecture=(784, 1024, 1024, 2048, 10),
                 p_input=0.8, p_hidden=0.5, convention="paper", init_std=0.01):
        super().__init__()
        if len(architecture) < 2 or any(int(n) != n or n <= 0 for n in architecture):
            raise ValueError("architecture must contain at least two positive widths")
        modules = [nn.Flatten()]
        for i, (n_in, n_out) in enumerate(zip(architecture, architecture[1:])):
            modules.extend([Dropout(p_input if i == 0 else p_hidden, convention),
                            nn.Linear(n_in, n_out)])
            if i < len(architecture) - 2:
                modules.append(nn.ReLU())
        self.net = nn.Sequential(*modules)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=init_std)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.net(x)


def build_model(config):
    dataset = config.get("dataset", "mnist").lower()
    model_type = config.get("model", "mlp").lower()

    if dataset in {"cifar", "cifar10", "cifar-10"} or model_type == "convnet":
        return build_convnet(config)

    if model_type != "mlp" or dataset != "mnist":
        raise NotImplementedError(f"Unsupported model '{model_type}' for dataset '{dataset}'")
    if config.get("activation", "relu") != "relu":
        raise ValueError("Only the planned ReLU architecture is implemented")
    enabled = config.get("dropout", False)
    return MLP(config.get("architecture", [784, 1024, 1024, 2048, 10]),
               config.get("dropout_p_input", 0.8) if enabled else 1.0,
               config.get("dropout_p_hidden", 0.5) if enabled else 1.0,
               config.get("dropout_convention", "paper"), config.get("init_std", 0.01))
