from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple
import os
from pathlib import Path
import torch
from torch.utils.data import DataLoader, random_split, Dataset
from torchvision import transforms, datasets
import lightning as L
from .utils.download import ensure_dataset_zip, ensure_extracted


@dataclass
class DataConfig:
    dataset_url: str
    cache_dir: str
    extract_dir: str
    image_size: int
    batch_size: int
    num_workers: int
    seed: int
    val_split: float


class ScenesDataModule(L.LightningDataModule):
    """
    Lightning DataModule:
    - скачивает и кэширует датасет через requests
    - готовит train/val/test загрузчики
    """

    def __init__(self, cfg: DataConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.train_ds: Optional[Dataset] = None
        self.val_ds: Optional[Dataset] = None
        self.test_ds: Optional[Dataset] = None

        self.train_tf = transforms.Compose([
            transforms.Resize(self.cfg.image_size),
            transforms.CenterCrop(self.cfg.image_size),
            #transforms.RandomHorizontalFlip(),
            #transforms.ColorJitter(),
            transforms.ToTensor(),
        ])
        self.test_tf = transforms.Compose([
            transforms.Resize(self.cfg.image_size),
            transforms.CenterCrop(self.cfg.image_size),
            transforms.ToTensor(),
        ])

    def prepare_data(self) -> None:
        # Скачиваем и распаковываем один раз (на CPU-процессе)
        zip_path = ensure_dataset_zip(self.cfg.dataset_url, self.cfg.cache_dir)
        ensure_extracted(zip_path, self.cfg.extract_dir)

    def setup(self, stage: Optional[str] = None) -> None:
        root = Path(os.path.expanduser(self.cfg.extract_dir))
        train_root = root / "Classification_data" / "train"
        test_root = root / "Classification_data" / "test"
        # На случай, если распаковка дала сразу .../Classification_data
        if not train_root.exists():
            train_root = root / "train"
            test_root = root / "test"

        full_train = datasets.ImageFolder(str(train_root), transform=self.train_tf)
        test_ds = datasets.ImageFolder(str(test_root), transform=self.test_tf)

        # Делаем стабильный сплит на train/val
        g = torch.Generator().manual_seed(self.cfg.seed)
        val_len = int(len(full_train) * self.cfg.val_split)
        train_len = len(full_train) - val_len
        train_ds, val_ds = random_split(full_train, [train_len, val_len], generator=g)

        self.train_ds = train_ds
        self.val_ds = val_ds
        self.test_ds = test_ds

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_ds, batch_size=self.cfg.batch_size, shuffle=True,
            num_workers=self.cfg.num_workers, pin_memory=False,
            persistent_workers=False, drop_last=True
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_ds, batch_size=self.cfg.batch_size, shuffle=False,
            num_workers=self.cfg.num_workers, pin_memory=False,
            persistent_workers=False, drop_last=False
        )


    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_ds, batch_size=self.cfg.batch_size, shuffle=False,
            num_workers=self.cfg.num_workers, pin_memory=False,
            persistent_workers=False, drop_last=False
        )
