
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

torch.manual_seed(42)

transform = transforms.ToTensor()

train_data = datasets.MNIST(
    root="./data", train=True, download=True, transform=transform
)

test_data = datasets.MNIST(
    root="./data", train=False, download=True, transform=transform
)

train_data = Subset(train_data, range(3000))
test_data = Subset(test_data, range(500))

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10)
        )

    def forward(self, x):
        return self.model(x)


optimizers = {
    "SGD": lambda p: optim.SGD(p, lr=0.1),
    "Momentum": lambda p: optim.SGD(p, lr=0.05, momentum=0.9),
    "AdaGrad": lambda p: optim.Adagrad(p, lr=0.01),
    "RMSProp": lambda p: optim.RMSprop(p, lr=0.001, alpha=0.9),
    "Adam": lambda p: optim.Adam(p, lr=0.001)
}

criterion = nn.CrossEntropyLoss()
results = {}
loss_history = {}
accuracy_history = {}

print("Training images:", len(train_data))
print("Testing images:", len(test_data))

for name, create_optimizer in optimizers.items():

    torch.manual_seed(42)

    model = CNN()
    optimizer = create_optimizer(model.parameters())

    losses = []
    accuracies = []

    print("\nOptimizer:", name)

    for epoch in range(1, 6):

        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

        avg_loss = total_loss / total
        accuracy = 100 * correct / total

        losses.append(avg_loss)
        accuracies.append(accuracy)

        print(
            f"Epoch {epoch}: Loss = {avg_loss:.4f}, "
            f"Accuracy = {accuracy:.2f}%"
        )

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:

            outputs = model(images)
            predicted = outputs.argmax(1)

            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    test_accuracy = 100 * correct / total

    results[name] = test_accuracy
    loss_history[name] = losses
    accuracy_history[name] = accuracies

    print(f"Test Accuracy: {test_accuracy:.2f}%")

print("\nFINAL OPTIMIZER COMPARISON")
print("-" * 50)

print(f"{'Optimizer':<15}{'Loss':<15}{'Test Accuracy'}")

for name in results:
    print(
        f"{name:<15}"
        f"{loss_history[name][-1]:<15.4f}"
        f"{results[name]:.2f}%"
    )

best = max(results, key=results.get)

print("\nBest Optimizer:", best)
print(f"Best Accuracy: {results[best]:.2f}%")

plt.figure(figsize=(9, 5))

for name, losses in loss_history.items():
    plt.plot(range(1, 6), losses, marker="o", label=name)

plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Optimizer Loss Comparison")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 5))

for name, accuracies in accuracy_history.items():
    plt.plot(range(1, 6), accuracies, marker="o", label=name)

plt.xlabel("Epoch")
plt.ylabel("Training Accuracy (%)")
plt.title("Optimizer Accuracy Comparison")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
plt.bar(results.keys(), results.values())
plt.xlabel("Optimizer")
plt.ylabel("Test Accuracy (%)")
plt.title("Final Optimizer Performance")
plt.ylim(0, 100)
plt.tight_layout()
plt.show()
