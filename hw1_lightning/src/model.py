from __future__ import annotations
from typing import Any, Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L


class SimpleCNN(nn.Module):
    """
    CNN из исходного скрипта, собранная в отдельный модуль.
    """
    def __init__(self, dropout: float = 0.5) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3,   32, 3, padding=1, stride=1)   # 64 -> 32
        self.conv2 = nn.Conv2d(32,  64, 3, padding=1, stride=1)   # 128 -> 64
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1, stride=1)   # 256 -> 128
        self.conv4 = nn.Conv2d(128, 256, 3, padding=1, stride=1)  # 512 -> 256
        self.pool = nn.MaxPool2d(2)

        self.fc1 = nn.LazyLinear(128)  # 512 -> 256
        self.fc2 = nn.Linear(128, 6)

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.BatchNorm1d(128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = self.pool(F.relu(self.conv4(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.norm(x)
        x = self.fc2(x)
        return x


class LitClassifier(L.LightningModule):
    """
    Lightning-обёртка: логирует train/val loss и accuracy,
    настраивает оптимизатор и LR scheduler.
    """
    def __init__(self, lr: float = 1e-2, weight_decay: float = 0.0,
                 step_size: int = 2, gamma: float = 0.98,
                 dropout: float = 0.5) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.net = SimpleCNN(dropout=dropout)
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def _shared_step(self, batch, stage: str) -> torch.Tensor:
        x, y = batch
        y_hat = self(x)
        loss = self.criterion(y_hat, y)

        preds = torch.argmax(y_hat, dim=1)
        acc = (preds == y).float().mean()

        self.log(f"{stage}_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log(f"{stage}_acc", acc,  prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, "val")

    def configure_optimizers(self):
        opt = torch.optim.SGD(self.parameters(), lr=self.hparams.lr,
                              weight_decay=self.hparams.weight_decay)
        sch = torch.optim.lr_scheduler.StepLR(
            opt, step_size=self.hparams.step_size, gamma=self.hparams.gamma
        )
        return {"optimizer": opt, "lr_scheduler": sch}
