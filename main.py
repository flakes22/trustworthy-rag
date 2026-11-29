"""Run an offline check of the project configuration."""

import logging

from src.config import DOCS_VERSION, configure_logging, load_settings, set_seed


def main() -> None:
    settings = load_settings()
    configure_logging(settings.log_level)
    set_seed(settings.seed)
    logging.getLogger("trustworthy_rag").info(
        "Environment ready (Python docs %s, seed %d, provider %s)",
        DOCS_VERSION, settings.seed, settings.llm_provider,
    )


if __name__ == "__main__":
    main()
