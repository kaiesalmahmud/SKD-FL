"""Resolve paths relative to the repository root, so scripts work from any directory."""
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))


def resolve_path(path):
    """Return ``path`` unchanged if it is ``None`` or absolute, else join it to the repo root."""
    if path is None or os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(REPO_ROOT, path))
