import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader

SEQ_LENGTH = 7
HIDDEN_SIZE = 16
EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.001

torch.manual_seed(42)
np.random.seed(42)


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

    train_dataset = TensorDataset(
        X_train, y_train
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return train_loader, X_test, y_test


def build_lstm():
    lstm = nn.LSTM(
        input_size=1,
        hidden_size=HIDDEN_SIZE,
        batch_first=True
    )

    fc = nn.Linear(HIDDEN_SIZE, 1)

    optimizer = torch.optim.Adam(
        list(lstm.parameters()) + list(fc.parameters()),
        lr=LEARNING_RATE
    )

    criterion = nn.MSELoss()

    print("\nLSTM Architecture:")
    print(lstm)
    print(fc)

    return lstm, fc, optimizer, criterion


def train_model(lstm, fc, optimizer, criterion, train_loader):
    for epoch in range(EPOCHS):
        lstm.train()
        fc.train()
        total_loss = 0

        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()

            output, (hidden_state, cell_state) = lstm(X_batch)
            last_output = output[:, -1, :]
            prediction = fc(last_output)

            loss = criterion(prediction, y_batch)

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(
            f"Epoch {epoch + 1}/{EPOCHS}, "
            f"Loss: {total_loss / len(train_loader):.4f}"
        )


def evaluate_and_visualize(lstm, fc, X_test, y_test):
    lstm.eval()
    fc.eval()

    with torch.no_grad():
        output, (hidden_state, cell_state) = lstm(X_test)
        last_output = output[:, -1, :]
        predictions = fc(last_output)

    predictions = predictions.numpy().flatten()
    actual = y_test.numpy().flatten()

    mse = np.mean((actual - predictions) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(actual - predictions))

    print("\nModel Performance:")
    print(f"MSE: {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")

    results = pd.DataFrame({
        "Actual Temperature": actual[:10],
        "Predicted Temperature": predictions[:10]
    })

    print(results.round(2))

    plt.figure(figsize=(12, 5))
    plt.plot(actual, label="Actual Temperature")
    plt.plot(predictions, label="Predicted Temperature")
    plt.xlabel("Days")
    plt.ylabel("Minimum Temperature (°C)")
    plt.title("LSTM - Temperature Prediction")
    plt.legend()
    plt.show()


def predict_future_temperature(lstm, fc, recent_data):
    input_data = torch.tensor(
        recent_data[-SEQ_LENGTH:],
        dtype=torch.float32
    ).unsqueeze(0).unsqueeze(-1)

    lstm.eval()
    fc.eval()

    with torch.no_grad():
        output, (hidden_state, cell_state) = lstm(input_data)
        last_output = output[:, -1, :]
        prediction = fc(last_output)

    predicted_temp = prediction.item()

    print(f"\nPredicted Next Day Temperature: {predicted_temp:.2f} °C")


def main():
    data = load_dataset()

    train_data, test_data = split_data(data)

    train_loader, X_test, y_test = prepare_tensors(
        train_data, test_data
    )

    lstm, fc, optimizer, criterion = build_lstm()

    train_model(lstm, fc, optimizer, criterion, train_loader)

    evaluate_and_visualize(lstm, fc, X_test, y_test)

    predict_future_temperature(lstm, fc, data)


if __name__ == "__main__":
    main()