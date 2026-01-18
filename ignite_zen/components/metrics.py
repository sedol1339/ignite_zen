from abc import ABC, abstractmethod
from typing import Any
import torch
from ignite.metrics import Metric
from ignite.exceptions import NotComputableError

# We need to manually handle device synchronization for the final result
from ignite.distributed import one_rank_only
import ignite.distributed as idist


class BatchMetric(Metric, ABC):
    @abstractmethod
    def compute_last_batch(self) -> Any: ...

class StatefulAccuracy(BatchMetric):
    def __init__(self, output_transform=lambda x: x, device="cpu"):
        self.last_batch_accuracy = 0.0
        self._num_correct = 0
        self._num_examples = 0
        super(StatefulAccuracy, self).__init__(output_transform=output_transform, device=device)
        self.required_output_keys = ('y_pred', 'y')

    def reset(self):
        self._num_correct = 0
        self._num_examples = 0

    def update(self, output):
        y_pred, y = output

        if y_pred.ndim > 1:
            indices = torch.argmax(y_pred, dim=-1)
        else:
            indices = y_pred

        correct = torch.eq(indices, y).view(-1)
        
        batch_correct = torch.sum(correct).item()
        batch_total = correct.shape[0]

        if batch_total > 0:
            self.last_batch_accuracy = batch_correct / batch_total
        else:
            self.last_batch_accuracy = 0.0

        self._num_correct += batch_correct
        self._num_examples += batch_total

    def compute(self):
        if self._num_examples == 0:
            raise NotComputableError("Accuracy must have at least one example before it can be computed.")
        
        total_correct = idist.all_reduce(self._num_correct)
        total_examples = idist.all_reduce(self._num_examples)
        
        return total_correct / total_examples
    
    def compute_last_batch(self) -> float:
        return self.last_batch_accuracy