import torch
import torch.nn as nn
import torch.nn.functional as F  # Add this line

C_in = 2
C_out = 4

linear_layer = nn.Linear(C_in, C_out)

linear_layer.weight.data = torch.tensor([[0.1, 0.2],
                                          [0.3, 0.4],
                                          [0.5, 0.6],
                                          [0.7, 0.8]])

linear_layer.bias.data = torch.tensor([0.5, 0.6, 0.7, 0.8])

input_vector = torch.tensor([0.5, -0.5])

def main():
    x = torch.tensor([[[0.5, -0.5]]])
    fc = nn.Linear(2, 8)
    torch.manual_seed(1337)
    fc.weight.data = torch.randn(8, 2)
    fc.bias.data = torch.randn(8)
    x_expanded = fc(x)
    x_activated = F.gelu(x_expanded)
    print("Activated Output:", x_activated)
    # output = linear_layer(input_vector)
    # print("Output:", x_expanded)

if __name__ == "__main__":
    main()
                            