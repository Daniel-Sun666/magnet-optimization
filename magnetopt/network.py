import numpy as np
import torch
from torch import nn

class EasyNet_Angel2(nn.Module):

    def __init__(self, state_shape, action_shape):
        super().__init__()
        action_dim = int(np.prod(action_shape))
        output_dim = action_dim
        self.conv1 = nn.Conv3d(1, 64, kernel_size=7, stride=(2, 2, 2), padding=(3, 3, 3), bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=(3, 3, 3), stride=2, padding=1)
        self.conv2 = nn.Conv3d(64, 128, kernel_size=3, stride=(2, 2, 2), padding=(1, 1, 1), bias=False)
        self.bn2 = nn.BatchNorm3d(128)
        self.conv3 = nn.Conv3d(128, 512, kernel_size=3, stride=(2, 2, 2), padding=(1, 1, 1), bias=False)
        self.bn3 = nn.BatchNorm3d(512)
        self.SPP = SPP(512, 512)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(nn.Linear(3584, output_dim))
        self.fc2 = nn.Linear(3584, output_dim * 2)
        self.fc3 = nn.Linear(3584, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.SPP(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x1 = self.fc(x)
        x2 = self.fc2(x)
        x3 = self.fc3(x)
        return (x1, x2, x3)

class SPP(nn.Module):

    def __init__(self, c1, c2, k=(5, 9, 13)):
        super(SPP, self).__init__()
        c_ = c1 // 2
        self.cv1 = nn.Conv3d(c1, c_, kernel_size=1, stride=(1, 1, 1), padding=(0, 0, 0), bias=False)
        self.bn1 = nn.BatchNorm3d(c_)
        self.bn2 = nn.BatchNorm3d(c2)
        self.act = nn.ReLU(inplace=True)
        self.cv2 = nn.Conv3d(c_ * (len(k) + 1), c2, kernel_size=1, stride=(1, 1, 1), padding=(0, 0, 0), bias=False)
        self.m = nn.ModuleList([nn.MaxPool3d(kernel_size=x, stride=1, padding=x // 2) for x in k])

    def forward(self, x):
        x = self.cv1(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.cv2(torch.cat([x] + [m(x) for m in self.m], 1))
        x = self.bn2(x)
        x = self.act(x)
        return x
