import torch
import torch.nn as nn

def main():
    x_token = torch.tensor([[[0.1, 0.2, 0.3, 0.4]]])
    mean = x_token.mean(dim=-1, keepdim=True)
    std = x_token.std(dim=-1, keepdim=True)
    layernorm_output = (x_token - mean) / (std + 1e-5)
    print("LayerNorm output:", layernorm_output)
    gamma = torch.tensor([1.0, 1.0, 1.0, 1.0])
    beta = torch.tensor([0.0, 0.0, 0.0, 0.0])
    layernorm_output = gamma*x_token + beta

if __name__ == "__main__":
    main()
