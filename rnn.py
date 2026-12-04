import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import TensorDataset, DataLoader



SEQ_LENGTH = 7
HIDDEN_SIZE = 16
EPOCHS = 10
BATCH_SIZE = 32
LEARNING_RATE = 0.001

torch.manual_seed(42)
np.random.seed(42)


# 1. Load Dataset

def load_dataset():

    df = pd.read_csv("daily-min-temperatures.csv")
    data = df["Temp"].values.astype(np.float32)

    print("Dataset:")
    print(df.head())

    print("\nTotal records:", len(data))

    return data



def split_data(data):

    split = int(len(data) * 0.8)

    train_data = data[:split]
    test_data = data[split:]

    print("\nTraining records:", len(train_data))
    print("Testing records:", len(test_data))

    return train_data, test_data



def create_sequences(data):

    X, y = [], []

    for i in range(len(data) - SEQ_LENGTH):

        X.append(data[i:i + SEQ_LENGTH])
        y.append(data[i + SEQ_LENGTH])

    return np.array(X), np.array(y)


def prepare_tensors(train_data, test_data):

    X_train, y_train = create_sequences(train_data)

    test_input = np.concatenate(
        (train_data[-SEQ_LENGTH:], test_data)
    )

    X_test, y_test = create_sequences(test_input)

    X_train = torch.tensor(
        X_train, dtype=torch.float32
    ).unsqueeze(-1)

    y_train = torch.tensor(
        y_train, dtype=torch.float32
    ).unsqueeze(-1)

    X_test = torch.tensor(
        X_test, dtype=torch.float32
    ).unsqueeze(-1)

    y_test = torch.tensor(
        y_test, dtype=torch.float32
    ).unsqueeze(-1)

    print("\nTensor Shapes:")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_test:", X_test.shape)
    print("y_test:", y_test.shape)

    train_dataset = TensorDataset(
        X_train, y_train
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return train_loader, X_test, y_test


def build_rnn():

    rnn = nn.RNN(
        input_size=1,
        hidden_size=HIDDEN_SIZE,
        batch_first=True
    )

    fc = nn.Linear(HIDDEN_SIZE, 1)

    optimizer = torch.optim.Adam(
        list(rnn.parameters()) +
        list(fc.parameters()),
        lr=LEARNING_RATE
    )

    criterion = nn.MSELoss()

    print("\nRNN Architecture:")
    print(rnn)
    print(fc)

    return rnn, fc, optimizer, criterion



def train_model(rnn, fc, optimizer,
                criterion, train_loader):

    print("\nTraining Started...\n")

    for epoch in range(EPOCHS):

        rnn.train()
        fc.train()

        total_loss = 0

        for X_batch, y_batch in train_loader:

            optimizer.zero_grad()

            # Forward Pass

            output, hidden = rnn(X_batch)

            last_output = output[:, -1, :]

            prediction = fc(last_output)

            # Calculate Loss

            loss = criterion(prediction, y_batch)

            # Backpropagation

            loss.backward()

            # Update Parameters

            optimizer.step()

            total_loss += loss.item()

        print(
            f"Epoch {epoch + 1}/{EPOCHS}, "
            f"Loss: {total_loss / len(train_loader):.4f}"
        )

    print("\nTraining Completed.")



def evaluate_and_visualize(rnn, fc, X_test, y_test):

    rnn.eval()
    fc.eval()

    with torch.no_grad():

        output, hidden = rnn(X_test)

        last_output = output[:, -1, :]

        predictions = fc(last_output)

    predictions = predictions.numpy().flatten()

    actual = y_test.numpy().flatten()

    # Performance Metrics

    mse = np.mean((actual - predictions) ** 2)

    rmse = np.sqrt(mse)

    mae = np.mean(np.abs(actual - predictions))

    print("\nModel Performance:")

    print(f"Mean Squared Error (MSE): {mse:.4f}")

    print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")

    print(f"Mean Absolute Error (MAE): {mae:.4f}")

    # Sample Predictions

    results = pd.DataFrame({
        "Actual Temperature": actual[:10],
        "Predicted Temperature": predictions[:10]
    })

    print("\nSample Predictions:")
    print(results.round(2))

    # Visualization

    plt.figure(figsize=(12, 5))

    plt.plot(actual, label="Actual Temperature")

    plt.plot(predictions, label="Predicted Temperature")

    plt.xlabel("Days")

    plt.ylabel("Minimum Temperature (°C)")

    plt.title("Simple RNN - Temperature Prediction")

    plt.legend()

    plt.show()


# 8. Predict Future Temperature

def predict_future_temperature(rnn, fc, recent_data):

    input_data = torch.tensor(
        recent_data[-SEQ_LENGTH:],
        dtype=torch.float32
    ).unsqueeze(0).unsqueeze(-1)

    rnn.eval()
    fc.eval()

    with torch.no_grad():

        output, hidden = rnn(input_data)

        last_output = output[:, -1, :]

        prediction = fc(last_output)

    predicted_temp = prediction.item()

    print("\nPrevious 7 Days Temperatures:")

    print(recent_data[-SEQ_LENGTH:])

    print(
        f"\nPredicted Next Day Temperature: "
        f"{predicted_temp:.2f} °C"
    )

    return predicted_temp


# 9. Main Function

def main():

    data = load_dataset()

    train_data, test_data = split_data(data)

    train_loader, X_test, y_test = prepare_tensors(
        train_data, test_data
    )

    rnn, fc, optimizer, criterion = build_rnn()

    train_model(
        rnn,
        fc,
        optimizer,
        criterion,
        train_loader
    )

    evaluate_and_visualize(
        rnn,
        fc,
        X_test,
        y_test
    )

    predict_future_temperature(
        rnn,
        fc,
        data
    )


if __name__ == "__main__":

    main()