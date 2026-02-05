from pathlib import Path
from typing import Any
from ignite.contrib.handlers import ProgressBar
from collections.abc import Callable
from ignite.metrics import Metric
from ignite.engine import Engine, Events

from ignite_zen.components.checkpoint_manager import CheckpointManager


def call_method(object: Any, method: str, *args: Any, **kwargs: Any) -> Any:
    return getattr(object, method)(*args, **kwargs)


def add_metrics(
    engine: Engine,
    metrics: dict[str, Metric] | None = None,
) -> None:
    for metric_name, metric in metrics.items(): # type: ignore
        metric.attach(engine, metric_name)


def add_handler(
    engine: Engine,
    event: Events,
    handler_fn: Callable[[Engine], None],
) -> None:
    engine.add_event_handler(event, handler_fn)

def add_progress_bar(engine: Engine):
    ProgressBar(persist=True).attach(
        engine, output_transform=lambda o: {"loss": o["loss"]}
    )

def maybe_resume(
    engine: Engine,
    resume_from: str | Path | None,
    checkpoint_manager: CheckpointManager,
):
    if resume_from:
        engine.load_state_dict(checkpoint_manager.load(resume_from))