import torch.nn as nn


class DemandNet(nn.Module):
    """
    Полносвязная нейросеть для прогнозирования спроса.
    Архитектура: Input -> h1 -> h2 -> h3 -> h4 -> 1
    Выход через Sigmoid, т.к. demand in [0, 1]
    """

    def __init__(self, input_size: int, h1: int, h2: int, h3: int, h4: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, h1),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(h2, h3),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(h3, h4),
            nn.ReLU(),

            nn.Linear(h4, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)