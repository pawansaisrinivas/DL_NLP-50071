
import torch

DATA = torch.tensor([
    [0., 0.],
    [0., 1.],
    [1., 0.],
    [1., 1.]
])

TARGET = torch.tensor([0., 0., 0., 1.])

def step(z):
    return (z > 0).float()

def predict(x, w, b):
    z = torch.dot(x, w) + b
    return step(z)

def train(data, target, lr=1.0, max_epochs=20):
    w = torch.zeros(2)
    b = torch.tensor(0.0)

    for epoch in range(1, max_epochs + 1):
        mistakes = 0

        for x, t in zip(data, target):
            y = predict(x, w, b)
            error = t - y

            if error != 0:
                w += lr * error * x
                b += lr * error
                mistakes += 1

        print(f"Epoch {epoch}: mistakes = {mistakes}, w = {w.tolist()}, b = {b.item()}")

        if mistakes == 0:
            break

    return w, b

def main():
    w, b = train(DATA, TARGET)

    print("\nLearned weights:", w)
    print("Learned bias:", b)

    print("\nx1 x2 | target | predicted")

    for x, t in zip(DATA, TARGET):
        print(f" {int(x[0])}  {int(x[1])} |   {int(t)}    |    {int(predict(x, w, b))}")

if __name__ == "__main__":
    main()
