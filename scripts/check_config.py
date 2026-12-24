"""Inspect required configuration values without creating a model."""
import argparse
from pathlib import Path


def missing_values(value, prefix=""):
    if isinstance(value, dict):
        return [item for key, sub in value.items()
                for item in missing_values(sub, f"{prefix}.{key}".strip("."))]
    if value is None:
        return [prefix]
    return []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    import yaml
    with args.config.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    missing = missing_values(config)
    if missing:
        print("Configuration is incomplete. Required values follow.")
        print("\n".join(missing))
        return 2
    print("No null placeholders remain. Model-specific validation still applies.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
