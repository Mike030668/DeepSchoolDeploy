# DeepSchoolDeploy — Homework 1

Этот проект является переработанной версией домашнего задания №1 курса **DeepSchool Lightning & CML**.

## Структура проекта
- `configs/config.yaml` — конфигурация обучения (данные, модель, тренер).
- `src/` — исходный код:
  - `datamodule.py` — DataModule для скачивания и подготовки датасета.
  - `model.py` — PyTorch Lightning модель (CNN).
  - `train.py` — точка входа для запуска обучения.
  - `utils/download.py` — функции для скачивания и кеширования датасета.
- `requirements.txt` — список зависимостей.
- `Makefile` / `make.bat` — команды для Linux/Mac и Windows.

## Установка
```bash
# создать окружение (пример для Windows)
py -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Запуск обучения

### На Windows:
```bash
.\make.bat train_full   # полный прогон
.\make.bat train_fast   # быстрый тест (2 эпохи, часть данных)
.\make.bat tensorboard  # запуск TensorBoard
```

### На Linux/Mac:
```bash
make setup
make train
make tensorboard
```

## Результаты

Логи обучения и графики сохраняются в папке:

lightning_logs/


### Для визуализации:

```bash
tensorboard --logdir lightning_logs
```

## Дополнительно

ClearML можно включить через параметр logging.use_clearml: true в configs/config.yaml.

Код отформатирован под black, isort, проверка линтингом flake8.


---

###  .gitignore
Создать файл `.gitignore` в корне проекта:

```bash
Python

pycache/
*.pyc
*.pyo
*.pyd
*.pkl
*.log

Virtual env

.venv/
env/
venv/

Data / cache

*.zip
*.npy
*.pt
*.pth
*.ckpt
lightning_logs/
.cache/
~/.cache/

VSCode

.vscode/

OS

.DS_Store
Thumbs.db
```
