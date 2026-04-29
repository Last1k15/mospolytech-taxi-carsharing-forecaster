import torch as t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .dataclass import MainConfig


def train(mainConfig: MainConfig):

    print("\n--- TRAINING ---")

    train_losses = []
    test_losses  = []

    mainConfig.model.train()

    for epoch in range(mainConfig.epochs):
        # forward + backward
        mainConfig.optimizer.zero_grad()
        pred = mainConfig.model(mainConfig.input_data.train.x).squeeze()
        loss = mainConfig.loss(pred, mainConfig.input_data.train.y)
        loss.backward()
        mainConfig.optimizer.step()

        train_losses.append(loss.item())

        # validation (без градиентов)
        with t.no_grad():
            mainConfig.model.eval()
            val_pred = mainConfig.model(mainConfig.input_data.test.x).squeeze()
            val_loss = mainConfig.loss(val_pred, mainConfig.input_data.test.y)
            test_losses.append(val_loss.item())
            mainConfig.model.train()

        mainConfig.scheduler.step(val_loss)

        if (epoch + 1) % 100 == 0:
            lr = mainConfig.optimizer.param_groups[0]["lr"]
            print(f"Epoch [{epoch+1:>4}/{mainConfig.epochs}]  "
                  f"train_loss={loss.item():.5f}  "
                  f"val_loss={val_loss.item():.5f}  "
                  f"lr={lr:.2e}")

    # сохранение весов
    t.save(mainConfig.model.state_dict(), mainConfig.output_name)
    print(f"\nModel saved -> {mainConfig.output_name}")

    # график потерь
    plt.figure(figsize=(10, 4))
    plt.plot(train_losses, label="Train loss")
    plt.plot(test_losses,  label="Val loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Training curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig("training_curve.png", dpi=150)
    print("Loss plot saved -> training_curve.png")
    plt.close()


def evaluate(mainConfig: MainConfig):

    print("\n--- DATASET CHECK ---")

    mainConfig.model.eval()
    with t.no_grad():
        pred = mainConfig.model(mainConfig.input_data.check.x).squeeze()
        loss = mainConfig.loss(pred, mainConfig.input_data.check.y)
        mae  = t.mean(t.abs(pred - mainConfig.input_data.check.y))
        print(f"Check MSE: {loss.item():.5f}  |  Check MAE: {mae.item():.5f}")

        plt.figure(figsize=(6, 6))
        plt.scatter(
            mainConfig.input_data.check.y.numpy(),
            pred.numpy(),
            alpha=0.4, s=15
        )
        plt.plot([0, 1], [0, 1], "r--", linewidth=1, label="Ideal")
        plt.xlabel("Real demand")
        plt.ylabel("Predicted demand")
        plt.title("Check set: Real vs Predicted")
        plt.legend()
        plt.tight_layout()
        plt.savefig("check_scatter.png", dpi=150)
        print("Check scatter saved -> check_scatter.png")
        plt.close()