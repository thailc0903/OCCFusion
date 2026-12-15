"""Discover published cache directories across explicitly selected roots."""
from pathlib import Path


def cache_directories(roots):
    found = set()
    for value in roots:
        root = Path(value).resolve()
        if root.name.endswith('.pending'):
            raise ValueError('An unpublished staging directory cannot be a cache root')
        for npz in root.rglob('occupancy.npz'):
            folder = npz.parent.resolve()
            if not folder.is_relative_to(root):
                raise ValueError('Cache directory symlink escapes its configured root')
            relative = folder.relative_to(root)
            if any(part.startswith('.') or part.endswith('.pending') for part in relative.parts):
                continue
            found.add(folder)
    return sorted(found)
