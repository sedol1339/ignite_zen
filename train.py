import torch

import ignite.distributed as idist


def main(local_rank: int):
    from conf import example


if __name__ == "__main__":
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    with idist.Parallel(backend=backend) as parallel:
        parallel.run(main)