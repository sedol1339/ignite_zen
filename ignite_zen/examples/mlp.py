from dataclasses import dataclass

import ignite.distributed as idist
import torch
import torch.nn as nn
import torch.nn.functional as F
from ignite.engine import Engine
from torch import Tensor
from torch.optim import Optimizer

from ignite_zen.components.gradient_monitor import GradientMonitor


class MLP(nn.Module):
    """Simple MLP for MNIST."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        layers = []
        dims = [input_dim] + [hidden_dim] * num_layers

        for in_dim, out_dim in zip(dims[:-1], dims[1:], strict=True):
            layers.extend([
                nn.Linear(in_dim, out_dim),
                nn.LayerNorm(out_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])

        self.layers = nn.Sequential(*layers)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        x = x.view(x.size(0), -1)
        x = self.layers(x)
        return self.classifier(x)
    

@dataclass
class EvalStep:
    model: nn.Module

    def __call__(
        self, engine: Engine, batch: tuple[Tensor, Tensor]
    ) -> dict[str, Tensor]:
        self.model.eval()
        x, y = batch
        x, y = x.to(idist.device()), y.to(idist.device())
        with torch.no_grad():
            logits = self.model(x)
        return {
            "y": y,
            "y_pred": logits,
        }


@dataclass
class TrainStep:
    model: nn.Module
    optimizer: Optimizer
    gradient_monitor: GradientMonitor | None = None
    gradient_clip_norm: float | None = None

    def __call__(
        self, engine: Engine, batch: tuple[Tensor, Tensor]
    ) -> dict[str, Tensor | float]:
        self.model.train()
        x, y = batch
        x, y = x.to(idist.device()), y.to(idist.device())

        self.optimizer.zero_grad()
        logits = self.model(x)

        loss = F.cross_entropy(logits, y)
        loss.backward()

        if self.gradient_clip_norm is not None:
            nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.gradient_clip_norm,
            )

        if self.gradient_monitor:
            self.gradient_monitor.maybe_log(engine.state.iteration)
        self.optimizer.step()

        return {
            "loss": loss.item(),
            "y": y.detach(),
            "y_pred": logits.detach(),
        }