"""CIFAR-10 ConvNet with per-layer Dropout (paper Section 6.2 and Appendix B.2).

Architecture:
- 3 convolutional layers: 96, 128, 256 filters, 5x5 kernels, stride 1.
- Each conv layer followed by ReLU and 3x3 max-pooling with stride 2.
- 2 fully connected layers: 2048 units each, ReLU.
- Output linear layer: 10 units (or num_classes).
- Retention probabilities p = (0.9, 0.75, 0.75, 0.5, 0.5, 0.5) from input to top.
"""

import torch
from torch import nn
from .layers import Dropout


class ConvNet(nn.Module):
    """3 Conv + 2 FC convolutional network reproducing Srivastava et al. 2014."""

    def __init__(self,
                 conv_filters=(96, 128, 256),
                 conv_kernel=5,
                 pool_kernel=3,
                 pool_stride=2,
                 fc_units=(2048, 2048),
                 num_classes=10,
                 p_input=1.0,
                 p_conv=(1.0, 1.0, 1.0),
                 p_fc=(1.0, 1.0, 1.0),
                 convention="paper",
                 init_std=0.01):
        super().__init__()

        # Input dropout
        self.drop_in = Dropout(p_input, convention)

        # Conv Block 1
        self.conv1 = nn.Conv2d(3, conv_filters[0], kernel_size=conv_kernel, stride=1, padding=2)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=pool_kernel, stride=pool_stride, padding=1)

        # Conv Block 2
        self.drop_conv2 = Dropout(p_conv[1] if len(p_conv) > 1 else 1.0, convention)
        self.conv2 = nn.Conv2d(conv_filters[0], conv_filters[1], kernel_size=conv_kernel, stride=1, padding=2)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=pool_kernel, stride=pool_stride, padding=1)

        # Conv Block 3
        self.drop_conv3 = Dropout(p_conv[2] if len(p_conv) > 2 else 1.0, convention)
        self.conv3 = nn.Conv2d(conv_filters[1], conv_filters[2], kernel_size=conv_kernel, stride=1, padding=2)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=pool_kernel, stride=pool_stride, padding=1)

        # Calculate flattened spatial size dynamically
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 32, 32)
            out = self.pool3(self.relu3(self.conv3(
                self.pool2(self.relu2(self.conv2(
                    self.pool1(self.relu1(self.conv1(dummy)))))))))
            flat_dim = out.view(1, -1).size(1)

        self.flatten = nn.Flatten()

        # Fully connected layers
        p_fc1 = p_fc[0] if len(p_fc) > 0 else 1.0
        p_fc2 = p_fc[1] if len(p_fc) > 1 else 1.0
        p_out = p_fc[2] if len(p_fc) > 2 else 1.0

        self.drop_fc1 = Dropout(p_fc1, convention)
        self.fc1 = nn.Linear(flat_dim, fc_units[0])
        self.relu_fc1 = nn.ReLU()

        self.drop_fc2 = Dropout(p_fc2, convention)
        self.fc2 = nn.Linear(fc_units[0], fc_units[1])
        self.relu_fc2 = nn.ReLU()

        self.drop_out = Dropout(p_out, convention)
        self.fc_out = nn.Linear(fc_units[1], num_classes)

        # Initialize weights
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.normal_(m.weight, mean=0.0, std=init_std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        # Input dropout -> Conv1 -> ReLU -> Pool1
        x = self.drop_in(x)
        x = self.pool1(self.relu1(self.conv1(x)))

        # Dropout -> Conv2 -> ReLU -> Pool2
        x = self.drop_conv2(x)
        x = self.pool2(self.relu2(self.conv2(x)))

        # Dropout -> Conv3 -> ReLU -> Pool3
        x = self.drop_conv3(x)
        x = self.pool3(self.relu3(self.conv3(x)))

        # Flatten -> Dropout -> FC1 -> ReLU
        x = self.flatten(x)
        x = self.drop_fc1(x)
        x = self.relu_fc1(self.fc1(x))

        # Dropout -> FC2 -> ReLU
        x = self.drop_fc2(x)
        x = self.relu_fc2(self.fc2(x))

        # Dropout -> Output
        x = self.drop_out(x)
        x = self.fc_out(x)
        return x


def build_convnet(config):
    """Build a ConvNet instance configured from YAML settings."""
    arm = config.get("arm", "none")
    dropout_enabled = config.get("dropout", False)
    convention = config.get("dropout_convention", "paper")
    init_std = config.get("init_std", 0.01)
    arch = config.get("architecture", {})
    if isinstance(arch, dict):
        conv_filters = tuple(arch.get("conv_filters", [96, 128, 256]))
        fc_units = tuple(arch.get("fc_units", [2048, 2048]))
        conv_kernel = arch.get("conv_kernel", 5)
        pool_kernel = arch.get("pool_kernel", 3)
        pool_stride = arch.get("pool_stride", 2)
    else:
        conv_filters = (96, 128, 256)
        fc_units = (2048, 2048)
        conv_kernel = 5
        pool_kernel = 3
        pool_stride = 2

    num_classes = config.get("num_classes", 10)

    # Resolve layer retention probabilities based on arm and config
    if not dropout_enabled or arm == "none":
        p_input = 1.0
        p_conv = (1.0, 1.0, 1.0)
        p_fc = (1.0, 1.0, 1.0)
    elif arm == "dropout_fc":
        p_input = 1.0
        p_conv = (1.0, 1.0, 1.0)
        p_fc = tuple(config.get("dropout_p_fc", [0.5, 0.5, 0.5]))
    else:  # dropout_all or custom
        p_input = config.get("dropout_p_input", 0.9)
        p_conv = tuple(config.get("dropout_p_conv", [0.9, 0.75, 0.75]))
        p_fc = tuple(config.get("dropout_p_fc", [0.5, 0.5, 0.5]))

    # Ensure p_fc has 3 elements (fc1, fc2, fc_out)
    if len(p_fc) == 2:
        p_fc = (p_fc[0], p_fc[1], p_fc[1])

    return ConvNet(
        conv_filters=conv_filters,
        conv_kernel=conv_kernel,
        pool_kernel=pool_kernel,
        pool_stride=pool_stride,
        fc_units=fc_units,
        num_classes=num_classes,
        p_input=p_input,
        p_conv=p_conv,
        p_fc=p_fc,
        convention=convention,
        init_std=init_std,
    )
