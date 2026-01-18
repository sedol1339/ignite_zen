from collections.abc import Callable
import math

import torch.nn as nn

from ignite_zen.components.metric_loggers import MetricsLoggerProtocol


class GradientMonitor:
    """Logs gradient magnitudes at scheduled steps."""

    def __init__(
        self,
        model: nn.Module,
        logger: MetricsLoggerProtocol,
        should_run: Callable[[int], bool],
    ) -> None:
        self._model = model
        self._logger = logger
        self._should_run = should_run

    def maybe_log(self, step: int) -> None:
        if not self._should_run(step):
            return

        total_norm_sq = 0.0
        for name, param in self._model.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.norm(2).item()
                self._logger.log_scalar(f"grad/{name}", grad_norm, step)
                total_norm_sq += grad_norm ** 2

        self._logger.log_scalar("grad/total_norm", math.sqrt(total_norm_sq), step)