import torch
import torch.nn as nn

x_initial = torch.tensor([[[0.2, 0.1, 0.3, 0.4]]])

attention_output = torch.tensor([[[0.05, 0.15, 0.25, 0.35]]])
x_after_attn = x_initial + attention_output