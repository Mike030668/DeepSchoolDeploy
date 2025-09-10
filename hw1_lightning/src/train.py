from __future__ import annotations
import os
from dataclasses import asdict
from typing import Any
import lightning as L
from lightning.pytorch.loggers import TensorBoardLogger
from omegaconf import OmegaConf
import torch
from .model import LitClassifier
from .datamodule import ScenesDataModule, DataConfig


def main() -> None:

    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    torch.set_num_threads(4)

    # Загружаем конфиг
    cfg = OmegaConf.load("configs/config.yaml")

    # Сид
    L.seed_everything(int(cfg.data.seed), workers=True)

    # DataModule
    dm = ScenesDataModule(DataConfig(**cfg.data))

    # Модель
    model = LitClassifier(
        lr=cfg.model.lr,
        weight_decay=cfg.model.weight_decay,
        step_size=cfg.model.step_lr.step_size,
        gamma=cfg.model.step_lr.gamma,
        dropout=cfg.model.dropout,
    )

    # Логгер (TensorBoard по умолчанию)
    tb_logger = TensorBoardLogger(save_dir=cfg.trainer.default_root_dir, name="tb")

    # (опционально) ClearML
    if cfg.logging.get("use_clearml", False):
        try:
            from clearml import Task
            Task.init(
                project_name=cfg.logging.get("clearml_project_name", "DeepSchool"),
                task_name=cfg.logging.get("clearml_task_name", "HW1-Lightning"),
            )
        except Exception as e:
            print(f"[warn] ClearML не инициализирован: {e}")

    trainer = L.Trainer(
        logger=tb_logger,
        max_epochs=cfg.trainer.max_epochs,
        accelerator=cfg.trainer.accelerator,
        devices=cfg.trainer.devices,
        precision=cfg.trainer.precision,
        log_every_n_steps=cfg.trainer.log_every_n_steps,
        overfit_batches=cfg.trainer.overfit_batches,
        default_root_dir=cfg.trainer.default_root_dir,
        enable_progress_bar=False,
        deterministic=cfg.trainer.get("deterministic", False),
        gradient_clip_val=cfg.trainer.get("gradient_clip_val", 0.0),
    )


    # Тренировка + валидация
    trainer.fit(model, datamodule=dm)

    # (необязательно) тест
    # trainer.test(model, datamodule=dm)


if __name__ == "__main__":
    main()
