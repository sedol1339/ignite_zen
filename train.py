from omegaconf import DictConfig
import hydra

from ignite_zen.once import initialize_with_custom_references


@hydra.main(version_base=None, config_path='conf', config_name='example')
def main(cfg: DictConfig) -> None:
    initialize_with_custom_references(cfg)

if __name__ == "__main__":
    main()