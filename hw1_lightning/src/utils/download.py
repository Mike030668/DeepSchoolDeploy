from __future__ import annotations
import os
import zipfile
from pathlib import Path
from typing import Optional
import requests


def ensure_dataset_zip(url: str, cache_dir: str) -> Path:
    """
    Скачивает ZIP в cache_dir (если его там нет). Возвращает путь к ZIP.
    """
    cache = Path(os.path.expanduser(cache_dir))
    cache.mkdir(parents=True, exist_ok=True)
    zip_path = cache / "dataset.zip"

    if zip_path.exists() and zip_path.stat().st_size > 0:
        return zip_path

    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        tmp = zip_path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        tmp.replace(zip_path)
    return zip_path


def ensure_extracted(zip_path: Path, extract_dir: str) -> Path:
    """
    Распаковывает zip, если целевая папка ещё не существует.
    Возвращает путь к extract_dir.
    """
    target = Path(os.path.expanduser(extract_dir))
    if target.exists() and any(target.iterdir()):
        return target
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target.parent)
        # Если архив содержит папку Classification_data, она окажется рядом с extract_dir.
        # На всякий случай синхронизируем путь:
        maybe = target.parent / "Classification_data"
        if maybe.exists():
            return maybe
    return target
