# type: ignore

import torch

import ignite.distributed as idist
from ignite.engine import Events, Engine

from ignite_zen.components.checkpoint_manager import CheckpointManager, get_checkpoint_manager_handler
from ignite_zen.components.eval_handler import EvalHandler
from ignite_zen.components.gradient_monitor import GradientMonitor
from ignite_zen.components.utils import add_handler, add_metrics, add_progress_bar, maybe_resume, get_parameters
from ignite_zen.components.metric_loggers import TensorBoardLogger, MetricLogger
from ignite_zen.components.schedules import EventFilter, LogScaleScheduler
from ignite_zen.components.metrics import StatefulAccuracy

from ignite_zen.examples.mnist import create_mnist_dataloader
from ignite_zen.examples.mlp import MLP, EvalStep, TrainStep


# set parameters
max_epochs = 100
checkpoint_interval = 100
log_interval = 10
checkpoint_dir = "./checkpoints"
gradient_clip_norm = 1.0
resume_from = ''
batch_size = 32
learning_rate = 0.001
log_dir = "./logs"

# setup logger

tensorboard_logger = TensorBoardLogger(log_dir)

# get dataset, dataloader, model, optimizer

train_loader = create_mnist_dataloader(batch_size=batch_size, train=True)
eval_loader = create_mnist_dataloader(batch_size=batch_size, train=False)

model = idist.auto_model(MLP(input_dim=784, num_classes=10))

optimizer = idist.auto_optim(
    torch.optim.Adam(get_parameters(model), lr=learning_rate)
)

# add checkpoint manager

checkpoint_manager = CheckpointManager(
    checkpoint_dir=checkpoint_dir,
    model=model,
    optimizer=optimizer,
)

# setup schedules to use for actions

gradient_scheduler = LogScaleScheduler()
validation_scheduler = LogScaleScheduler()

# setup GNN-specific training routines and metrics

train_engine = Engine(TrainStep(
    model=model,
    optimizer=optimizer,
    gradient_clip_norm=gradient_clip_norm,
    gradient_monitor=GradientMonitor(
        model=model,
        logger=tensorboard_logger,
        should_run=gradient_scheduler,
    ),
))

eval_engine = Engine(EvalStep(model))

maybe_resume(
    engine=train_engine,
    resume_from=resume_from,
    checkpoint_manager=checkpoint_manager,
)

# add metrics

metrics = {'accuracy': StatefulAccuracy()}

add_metrics(
    train_engine,
    metrics=metrics
)

add_metrics(
    eval_engine,
    metrics=metrics
)

# add actions to train engine: validation,
# checkpoint saving, metric logging

add_handler(
    train_engine,
    Events.ITERATION_COMPLETED(event_filter=EventFilter(validation_scheduler)),
    EvalHandler(
        engine=eval_engine,
        eval_loader=eval_loader,
        logger=tensorboard_logger,
    ),
)

add_handler(
    train_engine,
    Events.ITERATION_COMPLETED(every=checkpoint_interval),
    get_checkpoint_manager_handler(checkpoint_manager, train_engine),
)

add_handler(
    train_engine,
    Events.ITERATION_COMPLETED(every=log_interval),
    MetricLogger(logger=tensorboard_logger, metrics=metrics),
)

add_progress_bar(train_engine)

# run train engine

train_engine.run(
    data=train_loader,
    max_epochs=max_epochs,
)