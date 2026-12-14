from __future__ import annotations

import importlib
from typing import Any, Iterator

from doc_checker.models import DocReference, DriftReport
from doc_checker.utils.parsers import MarkdownParser

from .base import DocArtifactChecker


def resolve_reference(reference: str) -> Any:
    """Return the Python object a dotted reference points at.

    Tries progressively shorter module prefixes (a.b.c → a.b → a) then
    getattr for remaining parts, so aliases of re-exported modules resolve.

    Args:
        reference: Dotted path like "pkg.module.Class.method".

    Raises:
        ImportError: No prefix/attribute combination resolves.
    """
    parts = reference.split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj: Any = importlib.import_module(".".join(parts[:i]))
            for attr in parts[i:]:
                obj = getattr(obj, attr)
            return obj
        except Exception:  # a module may raise anything at import
            continue
    raise ImportError(f"cannot resolve {reference!r}")


class ReferencesChecker(DocArtifactChecker):
    """Detect broken mkdocstrings ::: references that don't resolve."""

    def __init__(self, md_parser: MarkdownParser):
        self.md_parser = md_parser

    def collect(self) -> Iterator[DocReference]:
        """Yield all ::: refs from markdown files."""
        yield from self.md_parser.find_mkdocstrings_refs()

    def validate(self, item: DocReference, report: DriftReport) -> None:
        """Append unresolvable ref to report.broken_references."""
        if not self._is_valid_reference(item.reference):
            report.broken_references.append(
                f"{item.reference} in {item.file_path}:{item.line_number}"
            )

    def _is_valid_reference(self, reference: str) -> bool:
        """Check if dotted reference resolves to a Python object.

        Tries progressively shorter module prefixes (a.b.c → a.b → a) then
        getattr for remaining parts. Returns True if any combo succeeds.

        Args:
            reference: Dotted path like "pkg.module.Class.method".

        Returns:
            True if reference can be imported and resolved.
        """
        try:
            resolve_reference(reference)
        except ImportError:
            return False
        return True
