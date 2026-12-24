"""Weights-only fine-tuning through the same training implementation."""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--gpus", nargs="+", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args, options = parser.parse_known_args()
    import yaml
    from hightopoflow.utils.config_utils import overwrite_values
    with open(args.config, encoding="utf-8") as stream:
        config = overwrite_values(yaml.safe_load(stream), options)
    if not config.get("load_ckpt"):
        raise ValueError("Weights-only fine-tuning requires an external load_ckpt.")
    if config.get("resume_ckpt"):
        raise ValueError("Use the training entry for optimizer-state resume.")
    from scripts.train import main as train_main
    from hightopoflow.utils.random_seed import setup_seed
    setup_seed(args.seed)
    args.resume = None
    train_main(args, options)


if __name__ == "__main__":
    main()
