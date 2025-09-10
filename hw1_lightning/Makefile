PY=python

.PHONY: setup train tensorboard format lint

setup:
	$(PY) -m pip install -r requirements.txt

train:
	$(PY) -m src.train --config configs/config.yaml

tensorboard:
	tensorboard --logdir lightning_logs

format:
	isort src
	black src

lint:
	flake8 src
