"""Timestamped experiment paths, rotating run logs and atomic metadata writes."""

import gzip
import json
import logging
import shutil
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4


def write_json(path: Path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_text(path: Path, value: str):
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(value)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _compress_log(source, destination):
    with open(source, "rb") as original, gzip.open(destination, "wb") as compressed:
        shutil.copyfileobj(original, compressed)
    Path(source).unlink()


class RunLogger:
    def __init__(self, root: Path, name: str, directory: Path | None = None):
        self.name = name
        self.registry = root / "runs" / "registry.json"
        if directory is None:
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            directory = self.registry.parent / f"{timestamp}_{name}_{uuid4().hex[:8]}"
            for folder in ("logs", "metrics", "checkpoints", "plots"):
                (directory / folder).mkdir(parents=True)
            records = self.read_registry()
            records[name] = directory.name
            write_json(self.registry, records)
        self.directory = directory
        self.logger = logging.Logger(f"{name}.{directory.name}", logging.INFO)
        formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%H:%M:%S")
        file_handler = RotatingFileHandler(
            directory / "logs" / f"{name}.log", maxBytes=20 * 1024**2, backupCount=3,
            encoding="utf-8",
        )
        file_handler.namer = lambda filename: filename + ".gz"
        file_handler.rotator = _compress_log
        for handler in (logging.StreamHandler(), file_handler):
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

    def read_registry(self):
        if self.registry.is_file():
            return json.loads(self.registry.read_text(encoding="utf-8"))
        return {}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exception, traceback):
        if exception:
            self.logger.error("Run interrupted: %s", exception)
        for handler in self.logger.handlers[:]:
            self.logger.removeHandler(handler)
            handler.close()

    def info(self, text, *args):
        self.logger.info(text, *args)
