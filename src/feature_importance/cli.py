import argparse
import logging
from pathlib import Path

from .config import load_config
from .logging_utils import setup_logging
from .run import execute


logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=("Neural network feature importance analysis"))
    parser.add_argument(
        "--config",
        required=True,
        type=Path,
        help="Path to YAML configuration",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    setup_logging(config.runtime.log_level)

    logger.info("Configuration loaded.")
    execute(config,args.config)


if __name__ == "__main__":
    main()
