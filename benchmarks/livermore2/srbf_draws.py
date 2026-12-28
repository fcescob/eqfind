import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from urllib.parse import urljoin
from urllib.request import urlopen

import numpy as np

SETTINGS = json.loads(Path(__file__).with_name("settings.json").read_text())
_CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "srbf" / "draws" / SETTINGS["release"]


def _verify(path, sha256):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha256:
            raise ValueError(f"SHA-256 mismatch: {path}")


def _fetch(path, url, sha256):
    if path.exists():
        _verify(path, sha256)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        incoming = Path(tmp) / path.name
        with urlopen(url, timeout=60) as response, incoming.open("wb") as out:
            while block := response.read(256 * 1024):
                out.write(block)
        _verify(incoming, sha256)
        incoming.replace(path)
    return path


def _read(path, count):
    with np.load(path, allow_pickle=False) as data:
        # Read only the identifiers, not the reference expressions.
        ids = [s.decode("ascii") for s in re.findall(rb'"eq_id"\s*:\s*"([\w.:/-]+)"', data["_meta"])]
        if len(ids) != count or len(set(ids)) != count:
            raise ValueError(f"Unexpected problem IDs: {path}")
        problems = []
        for i, problem_id in enumerate(ids):
            x, y, xv, yv = (data[f"p{i}__{key}"] for key in (
                "x_support", "y_support", "x_validation", "y_validation"))
            if not (x.ndim == 2 and x.shape == xv.shape and x.shape[0] == 512
                    and y.shape == yv.shape == (512, 1)
                    and x.dtype == y.dtype == xv.dtype == yv.dtype == np.float64):
                raise ValueError(f"Unexpected arrays: {path}, row {i}")
            problems.append((problem_id, x, y[:, 0], xv, yv[:, 0]))
    return problems


def load() -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    info = SETTINGS["draw"]
    url = SETTINGS["manifest"]
    manifest = _fetch(_CACHE / "manifest.json", url, SETTINGS["manifest_sha256"])
    catalog = json.loads(manifest.read_bytes())["catalogs"]["livermore2"]
    draw = catalog["files"][str(SETTINGS["repeat"])]
    if (any(catalog[key] != info[key] for key in ("source_sha256", "version", "problems"))
            or draw["sha256"] != info["draws_sha256"] or urljoin(url, draw["path"]) != info["draws_url"]):
        raise ValueError("Livermore 2 settings do not match the published manifest")
    path = _fetch(_CACHE / draw["path"], info["draws_url"], draw["sha256"])
    return _read(path, catalog["problems"])
