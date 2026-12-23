"""Hydra entry point for CARE3R training."""

from pathlib import Path

import hydra


@hydra.main(version_base="1.2", config_path="configs", config_name="base_h20")
def main(cfg):
    from .care3r_trainer import Care3rTrainer

    checkpoint_dir = Path(cfg.log.ckpt_dir)
    if not cfg.train.resume and not cfg.train.auto_resume:
        if checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
            raise FileExistsError(
                f"Training checkpoints already exist in {checkpoint_dir}. "
                "Set a new run name or explicitly resume."
            )
    trainer = Care3rTrainer(cfg)
    trainer.train()


if __name__ == "__main__":
    main()
