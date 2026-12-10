from __future__ import annotations

import inspect
import re

from doc_checker.constants import PULSER_REEXPORTS
from doc_checker.models import DocReference, DriftReport, SignatureInfo
from doc_checker.utils.code_analyzer import CodeAnalyzer
from doc_checker.utils.parsers import MarkdownParser

from .base import ApiChecker
from .references import resolve_reference


def _is_api_documented(
    api: SignatureInfo, documented: set[str], doc_names: dict[str, set[str]]
) -> bool:
    """Check if API is documented via any naming convention.

    Checks three patterns: (1) short name in module's doc_names set,
    (2) exact fqn match in documented, (3) suffix match for re-exports.

    Args:
        api: SignatureInfo with module and name attributes.
        documented: Set of all ::: reference strings found in docs.
        doc_names: Mapping of base module -> set of documented names/refs.

    Returns:
        True if API is documented via any naming pattern.
    """
    base = api.module.split(".")[0]
    return (
        api.name in doc_names.get(base, set())
        or f"{api.module}.{api.name}" in documented
        or any(ref.endswith(f".{api.name}") for ref in documented)
    )


def _keep_member(name: str, filters: list[str]) -> bool:
    """Apply mkdocstrings `filters` to a member name.

    Same rule as mkdocstrings-python: the last matching pattern decides, a
    leading "!" excludes; with no match the member is kept unless every
    pattern is an include.
    """
    keep: bool | None = None
    only_includes = True
    for pattern in filters:
        exclude = pattern.startswith("!")
        only_includes = only_includes and not exclude
        if re.search(pattern.removeprefix("!"), name):
            keep = not exclude
    return (not only_includes) if keep is None else keep


class ApiCoverageChecker(ApiChecker):
    """Flag public APIs missing from mkdocstrings ::: refs."""

    def __init__(
        self,
        code_analyzer: CodeAnalyzer,
        modules: list[str],
        ignore_submodules: set[str],
        md_parser: MarkdownParser,
        ignore_pulser_reexports: bool,
    ):
        super().__init__(code_analyzer, modules, ignore_submodules)
        self.md_parser = md_parser
        self.ignore_pulser_reexports = ignore_pulser_reexports

    def setup(self, report: DriftReport) -> None:
        """Build documented-names lookup from mkdocstrings refs."""
        refs = self.md_parser.find_mkdocstrings_refs()
        self.documented = {ref.reference for ref in refs}
        for doc_ref in refs:
            self.documented.update(
                f"{doc_ref.reference}.{name}" for name in self._rendered_members(doc_ref)
            )
        self.doc_names: dict[str, set[str]] = {m: set() for m in self.modules}
        for ref in self.documented:
            parts = ref.split(".")
            if len(parts) >= 2 and parts[0] in self.doc_names:
                self.doc_names[parts[0]].update([parts[-1], ref])

    def _rendered_members(self, ref: DocReference) -> list[str]:
        """Names of the public APIs a module-level ::: block renders.

        mkdocstrings expands a block pointing at a module to that module's
        members, so they need no ::: line of their own. Follows its defaults:
        only members with a docstring, and without `__all__` only the ones
        defined in the module itself (imports are not rendered). Honours the
        block's `members` (false / explicit list) and `filters` options.

        ponytail: options set globally in the docs config (handler defaults such
        as show_if_no_docstring, members, filters) are not read; add when a
        project relies on them.

        Args:
            ref: A ::: reference with its parsed block options.

        Returns:
            Member names, empty if ref is not a module or renders no members.
        """
        members = ref.options.get("members")
        if members is False or members == []:
            return []
        try:
            module = resolve_reference(ref.reference)
        except ImportError:
            return []
        if not inspect.ismodule(module):
            return []
        has_all = hasattr(module, "__all__")
        names = [
            api.name
            for api in self.code_analyzer.get_public_apis(module.__name__)
            if api.docstring
            and (
                has_all
                or getattr(getattr(module, api.name), "__module__", None)
                == module.__name__
            )
        ]
        if isinstance(members, list):  # explicit list: filters do not apply
            return [name for name in names if name in members]
        filters = ref.options.get("filters")
        if isinstance(filters, list):
            patterns = [f for f in filters if isinstance(f, str)]
            return [name for name in names if _keep_member(name, patterns)]
        return names

    def check_api(self, api: SignatureInfo, report: DriftReport) -> None:
        """Append undocumented API to report.missing_in_docs."""
        if self.ignore_pulser_reexports and api.name in PULSER_REEXPORTS:
            return
        if not _is_api_documented(api, self.documented, self.doc_names):
            report.missing_in_docs.append(f"{api.module}.{api.name}")
