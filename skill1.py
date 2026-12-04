
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

torch.manual_seed(42)

BATCH_SIZE = 64
SAMPLES_PER_DIGIT_TRAIN = 600
SAMPLES_PER_DIGIT_TEST = 100


def load_data():
    train = datasets.MNIST("./data", train=True, download=True)
    test = datasets.MNIST("./data", train=False, download=True)

    print("Full training images:", len(train))
    print("Full testing images:", len(test))

    return train, test


def show_samples(dataset):
    fig, axes = plt.subplots(2, 5, figsize=(10, 5))

    for i, ax in enumerate(axes.flat):
        image, label = dataset[i]
        ax.imshow(image, cmap="gray")
        ax.set_title(f"Label: {label}")
        ax.axis("off")

    plt.suptitle("MNIST Sample Images")
    plt.tight_layout()
    plt.show()


def plot_class_distribution(train, test):
    train_counts = torch.bincount(train.targets, minlength=10)
    test_counts = torch.bincount(test.targets, minlength=10)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].bar(range(10), train_counts)
    axes[0].set_title("Full Training Class Distribution")
    axes[0].set_xlabel("Digit")
    axes[0].set_ylabel("Number of Images")
    axes[0].set_xticks(range(10))

    axes[1].bar(range(10), test_counts, color="green")
    axes[1].set_title("Full Testing Class Distribution")
    axes[1].set_xlabel("Digit")
    axes[1].set_ylabel("Number of Images")
    axes[1].set_xticks(range(10))

    plt.tight_layout()
    plt.show()


def balanced_subset(dataset, samples_per_digit):
    indices = []

    for digit in range(10):
        digit_indices = torch.where(dataset.targets == digit)[0]
        indices.extend(digit_indices[:samples_per_digit].tolist())

    return Subset(dataset, indices)


def show_balanced_samples(dataset):
    fig, axes = plt.subplots(10, 5, figsize=(8, 14))

    for digit in range(10):
        count = 0

        for i in range(len(dataset)):
            image, label = dataset[i]

            if label == digit:
                axes[digit, count].imshow(image, cmap="gray")
                axes[digit, count].set_title(f"Digit {digit}")
                axes[digit, count].axis("off")
                count += 1

            if count == 5:
                break

    plt.suptitle("Five Examples of Each Digit")
    plt.tight_layout()
    plt.show()


def plot_subset_distribution(train, test, train_subset, test_subset):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    datasets_to_plot = [
        (train.targets, "Full Training Dataset"),
        (test.targets, "Full Testing Dataset"),
        (torch.tensor([train.targets[i] for i in train_subset.indices]),
         "Balanced Training Subset"),
        (torch.tensor([test.targets[i] for i in test_subset.indices]),
         "Balanced Testing Subset")
    ]

    for ax, (labels, title) in zip(axes.flat, datasets_to_plot):
        counts = torch.bincount(labels, minlength=10)
        ax.bar(range(10), counts)
        ax.set_title(title)
        ax.set_xlabel("Digit")
        ax.set_ylabel("Count")
        ax.set_xticks(range(10))

    plt.tight_layout()
    plt.show()


def inspect_pixels(dataset):
    image, label = dataset[0]
    pixels = torch.tensor(list(image.getdata()), dtype=torch.float32)
    pixels = pixels.reshape(28, 28)

    normalized = pixels / 255.0

    print("\nDigit label:", label)
    print("Image shape:", pixels.shape)
    print("Original pixel range:", pixels.min().item(), pixels.max().item())
    print("Normalized pixel range:",
          normalized.min().item(), normalized.max().item())
    print("Flattened image shape:", normalized.flatten().shape)

    print("\n28 x 28 Pixel Matrix:")
    print(pixels)

    plt.figure(figsize=(6, 5))
    plt.imshow(pixels, cmap="hot")
    plt.title(f"Pixel Heatmap - Digit {label}")
    plt.xlabel("Column")
    plt.ylabel("Row")
    plt.colorbar()
    plt.show()


def prepare_loaders(train_subset, test_subset):
    transform = transforms.ToTensor()

    train_subset.dataset.transform = transform
    test_subset.dataset.transform = transform

    train_loader = DataLoader(
        train_subset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_loader = DataLoader(
        test_subset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    images, labels = next(iter(train_loader))

    print("\nBatch images shape:", images.shape)
    print("Batch labels shape:", labels.shape)
    print("Flattened batch shape:", images.view(images.size(0), -1).shape)
    print("Batch pixel range:", images.min().item(), images.max().item())

    return train_loader, test_loader


def build_model(hidden_units=128):
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, hidden_units),
        nn.ReLU(),
        nn.Linear(hidden_units, 10)
    )

    return model


def inspect_model(model, train_loader):
    print("\nMLP Architecture:")
    print(model)

    print("\nModel Parameters:")

    for name, parameter in model.named_parameters():
        print(name, tuple(parameter.shape))

    total_params = sum(p.numel() for p in model.parameters())
    print("Total trainable parameters:", total_params)

    images, labels = next(iter(train_loader))

    flattened = model[0](images)
    hidden = model[1](flattened)
    activated = model[2](hidden)
    output = model[3](activated)

    print("\nLayer Dimensions:")
    print("Input:", images.shape)
    print("Flattened:", flattened.shape)
    print("Hidden layer:", hidden.shape)
    print("After ReLU:", activated.shape)
    print("Output:", output.shape)


def compare_hidden_units():
    print("\nHidden Layer Parameter Comparison:")

    for units in [64, 128, 256]:
        model = build_model(units)
        params = sum(p.numel() for p in model.parameters())
        print(f"Hidden units: {units}, Parameters: {params}")


def main():
    train, test = load_data()

    show_samples(train)
    plot_class_distribution(train, test)

    train_subset = balanced_subset(train, SAMPLES_PER_DIGIT_TRAIN)
    test_subset = balanced_subset(test, SAMPLES_PER_DIGIT_TEST)

    print("\nBalanced 10% Dataset:")
    print("Training images:", len(train_subset))
    print("Testing images:", len(test_subset))

    show_balanced_samples(train_subset)
    plot_subset_distribution(train, test, train_subset, test_subset)

    inspect_pixels(train)

    train_loader, test_loader = prepare_loaders(train_subset, test_subset)

    model = build_model()
    inspect_model(model, train_loader)

    compare_hidden_units()

    print("\nBalanced 20% Dataset Extension:")
    train_20 = balanced_subset(train, 1200)
    test_20 = balanced_subset(test, 200)

    print("Training images:", len(train_20))
    print("Testing images:", len(test_20))

    print("\nSkilling Session 1 Completed Successfully")


if __name__ == "__main__":
    main()
