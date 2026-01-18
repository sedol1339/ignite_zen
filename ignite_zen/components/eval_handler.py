from collections.abc import Iterable

from ignite.engine import Engine

from ignite_zen.components.metric_loggers import MetricsLoggerProtocol


class EvalHandler:
    def __init__(
        self,
        engine: Engine,
        eval_loader: Iterable,
        logger: MetricsLoggerProtocol,
    ) -> None:
        self._val_loader = eval_loader
        self._logger = logger
        self._engine = engine

    def __call__(self, engine: Engine):
        self._engine.run(self._val_loader)

        for name, value in self._engine.state.metrics.items():
            self._logger.log_scalar(f"val/{name}", value, engine.state.iteration)

        print('Evaluation done!')