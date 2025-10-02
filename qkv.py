import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass

     

def split_heads(x, num_heads):
    B, T, C = x.size()
    assert C % num_heads == 0
    head_dim = C // num_heads
    x = x.view(B, T, num_heads, head_dim)
    return x.permute(0, 2, 1, 3)
    # (B, num_heads, T, head_dim)

def main():
    B, T, C = 1, 4, 2
    x = torch.randn(B, T, C)  
    print(x) 

if __name__ == "__main__":
        main()