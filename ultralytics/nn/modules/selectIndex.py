# selectIndex.py
import torch.nn as nn


class SelectIndex(nn.Module):
    def __init__(self, index, ch_out=None):
        super(SelectIndex, self).__init__()
        self.index = index
        self.ch_out = ch_out  # 保存但不使用，只为兼容 Ultralytics

    def forward(self, x):
        # 如果 x 是列表或元组，选择指定索引的特征图
        if isinstance(x, (list, tuple)):
            result = x[self.index]
            # 移除了打印语句
        else:
            # 如果 x 是单个张量，直接返回
            result = x
        return result