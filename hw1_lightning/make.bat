IF "%1"=="train_fast" (
  python -c "from omegaconf import OmegaConf; cfg=OmegaConf.load('configs/config.yaml'); cfg.trainer.overfit_batches=0.02; cfg.trainer.max_epochs=2; OmegaConf.save(cfg,'configs/config.yaml'); print('Switched to FAST mode')"
  python -m src.train
  goto :eof
)

IF "%1"=="train_full" (
  python -c "from omegaconf import OmegaConf; cfg=OmegaConf.load('configs/config.yaml'); cfg.trainer.overfit_batches=0.0; cfg.trainer.max_epochs=5; OmegaConf.save(cfg,'configs/config.yaml'); print('Switched to FULL mode')"
  python -m src.train
  goto :eof
)
