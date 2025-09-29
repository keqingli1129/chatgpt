from dataclasses import dataclass, field

@dataclass
class User:
    id: int
    name: str
    email: str
    age: int = field(default=0)

# Sample usage of the User class
if __name__ == "__main__":
    user1 = User(id=1, name="Alice", email="alice@example.com", age=25)
    user2 = User(id=2, name="Bob", email="bob@example.com")  # age defaults to 0

    print(user1)
    print(user2)