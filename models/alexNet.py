import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

class LoopAlexNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        # channel progression (including input channel)
        # we will create conv layers between channels[i-1] -> channels[i]
        channels = [3, 64, 192, 384, 256, 256]
        # indices after which to apply MaxPool (1-based conv layer index)
        # in the manual version we pooled after conv1, conv2 and conv5 (roughly)
        pool_after = {1, 2, 5}

        layers = []
        for i in range(1, len(channels)):
            in_ch = channels[i-1]
            out_ch = channels[i]
            # conv + activation
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False))
            layers.append(nn.ReLU(inplace=True))
            # optional pooling after chosen layers
            if i in pool_after:
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))

        # features = sequence of conv/relu/(pool)
        self.features = nn.Sequential(*layers)

        # classifier (same as standard AlexNet style)
        # final feature map size for CIFAR variant is 256 x 4 x 4 -> 4096
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(256 * 4 * 4, 4096),
            nn.ReLU(inplace=True),

            nn.Dropout(p=0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),

            nn.Linear(4096, num_classes)
        )


    def forward(self, x):
        x = self.features(x)              # conv layers
        x = x.view(x.size(0), -1)         # flatten (B, 4096)
        x = self.classifier(x)            # classifier
        return x
