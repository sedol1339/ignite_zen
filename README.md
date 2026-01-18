# Ignite-Zen

An extension for PyTorch Ignite to build flexible and Hydra-compatible train loops:

- `train.py` contains zero hardcoded logic
- Your YAML config (see `conf/example.yaml`) acts as a blueprint, where the dependencies are resolved hierarchically.
- The `conf/example.yaml` is equivalent at runtime to `conf/example.py` (.py is given for comparison).