"""
A simple FC Pareto Set model.
"""

import torch
import torch.nn as nn
import time

class ParetoSetModel(torch.nn.Module):
    def __init__(self, n_dim, n_obj):
        super(ParetoSetModel, self).__init__()
        self.n_dim = n_dim
        self.n_obj = n_obj

        self.fc1 = nn.Linear(self.n_obj, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, self.n_dim)

    def forward(self, pref, inference=True):
        x = torch.relu(self.fc1(pref))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        x = torch.sigmoid(x)

        if inference is not None:
            M = self.n_dim - torch.round(self.n_dim * pref[:, 1])  # 将 M 转为整数类型
            sequence = torch.zeros_like(x)
            for i in range(len(pref)):
                top_indices = torch.topk(x[i], int(M[i]), dim=0).indices  # 将 M[i] 转为 Python 整数
                sequence[i].scatter_(0, top_indices, 1)  # 将这些索引处的值设置为 1
        else:
            sequence = torch.round(x)  # 将概率值转换为 0 或 1 类别
        # sequence = (torch.rand_like(x) < x).float()  # 按概率采样0-1序列
        #
        b = time.time()
        return x.to(torch.float64), sequence