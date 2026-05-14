from pathlib import Path


def repo_root() -> Path:
    """Return the IDS monorepo root."""
    return Path(__file__).resolve().parents[2]


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if needed and return its resolved path."""
    resolved = Path(path).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def resolve_repo_path(path: str | Path, project_root: str | Path | None = None) -> Path:
    """Resolve a path against the repo root, then an optional project root."""
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate

    root_candidate = repo_root() / candidate
    if root_candidate.exists():
        return root_candidate.resolve()

    if project_root is not None:
        project_candidate = Path(project_root).resolve() / candidate
        if project_candidate.exists():
            return project_candidate.resolve()

    return root_candidate.resolve()

