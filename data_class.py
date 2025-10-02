from dataclasses import dataclass, field
import torch
import torch.nn as nn

@dataclass
class User:
    id: int
    name: str
    email: str
    age: int = field(default=0)

@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.1
# Sample usage of the User class
if __name__ == "__main__":
    # user1 = User(id=1, name="Alice", email="alice@example.com", age=25)
    # user2 = User(id=2, name="Bob", email="bob@example.com")  # age defaults to 0

    # print(user1)
    # print(user2)

    # # Sample usage of the GPTConfig class
    # config = GPTConfig(vocab_size=10, block_size=3)
    # print(config)

    # vocab_size = config.vocab_size
    # block_size = config.block_size
    # n_layer = config.n_layer
    # n_head = config.n_head
    # n_embd = config.n_embd
    # dropout = config.dropout
    B, T, C = 2, 5, 2
    vocab_size = 10
    block_size = 8

    token_embedding_table = nn.Embedding(vocab_size, C)
    position_embedding_table = nn.Embedding(block_size, C)

    idx = torch.randint(0, vocab_size, (B, T))  # (B,T) array of integers
    tok_emb = token_embedding_table(idx)  # (B,T,C)
    pos = torch.arange(0, T, dtype=torch.long)  # (T)
    pos_emb = position_embedding_table(pos)  # (T,C)
    x = tok_emb + pos_emb  # (B,T,C)    
    print("Shape of token embedding:", tok_emb.shape)
    print("Shape of position embedding:", pos_emb.shape)
    print("Shape of combined embedding:", x.shape)