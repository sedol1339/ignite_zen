from dataclasses import asdict, dataclass
from typing import Any
import ignite.distributed as idist
import torch
import torch.nn as nn
from ignite.handlers import Checkpoint, DiskSaver, global_step_from_engine
from ignite.engine import Engine
from torch.optim import Optimizer

from pathlib import Path


class CheckpointManager:
    def __init__(
        self,
        checkpoint_dir: str | Path,
        model: nn.Module,
        optimizer: Optimizer | None = None,
        n_saved: int = 3,
    ) -> None:
        self._to_save: dict[str, Any] = {"model": model}
        if optimizer:
            self._to_save["optimizer"] = optimizer
        self.checkpoint_dir = Path(checkpoint_dir)
        self.n_saved = n_saved

    def load(self, checkpoint_path: str | Path) -> dict[str, Any]:
        """Load from checkpoint."""

        assert Path(checkpoint_path).exists()

        checkpoint = torch.load(
            checkpoint_path,
            map_location=idist.device(),
            weights_only=False,
        )

        Checkpoint.load_objects(to_load=self._to_save, checkpoint=checkpoint)

        return checkpoint["trainer"]


def get_checkpoint_manager_handler(
    checkpoint_manager: CheckpointManager,
    engine: Engine
) -> Checkpoint:
    return Checkpoint(
        # https://github.com/Project-MONAI/MONAI/issues/5#issuecomment-575270419
        to_save=checkpoint_manager._to_save | {'trainer': engine}, # type: ignore
        save_handler=DiskSaver(str(checkpoint_manager.checkpoint_dir), create_dir=True),
        n_saved=checkpoint_manager.n_saved,
        global_step_transform=global_step_from_engine(engine),
    )