from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from torch.utils.tensorboard import SummaryWriter
from ignite.engine import Engine
from ignite.metrics import Metric

from ignite_zen.components.metrics import BatchMetric


class MetricsLoggerProtocol(Protocol):
    """Protocol for metrics logging."""

    def log_scalar(self, tag: str, value: float, step: int) -> None: ...
    def flush(self) -> None: ...
    def close(self) -> None: ...


class TensorBoardLogger(MetricsLoggerProtocol):
    """Simple TensorBoard wrapper."""

    def __init__(self, log_dir: str | Path) -> None:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        self._writer = SummaryWriter(log_dir=str(log_dir))

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        # print(tag, value, step)
        self._writer.add_scalar(tag, value, step)

    def flush(self) -> None:
        self._writer.flush()

    def close(self) -> None:
        self._writer.close()

@dataclass
class MetricLogger:
    logger: MetricsLoggerProtocol
    metrics: dict[str, Metric] | None = None
    
    def __call__(self, engine: Engine):
        # log train_step outputs
        for name, value in engine.state.output.items(): # type: ignore
            if isinstance(value, (float, int, bool)):
                self.logger.log_scalar(
                    f"train/{name}",
                    value,
                    engine.state.iteration
                )
        # log attached metrics if they can be calculated per-batch
        for metric_name, metric in self.metrics.items(): # type: ignore
            if isinstance(metric, BatchMetric):
                self.logger.log_scalar(
                    f"train/{metric_name}",
                    metric.compute_last_batch(),
                    engine.state.iteration
                )