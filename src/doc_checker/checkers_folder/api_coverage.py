from __future__ import annotations

import dataclasses
import inspect
import re
from typing import Any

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


# mkdocstrings-python default for the `filters` option: hide private names.
DEFAULT_FILTERS = ["!^_[^_]"]


def _keep_member(name: str, filters: list[str]) -> bool:
    """Apply mkdocstrings `filters` to a member name.

    Same rule as mkdocstrings-python: the last matching pattern decides, a
    leading "!" excludes; with no match the member is kept unless every
    pattern is an include. An invalid regex is skipped.
    """
    keep: bool | None = None
    only_includes = True
    for pattern in filters:
        exclude = pattern.startswith("!")
        try:
            matched = re.search(pattern.removeprefix("!"), name)
        except re.error:
            continue
        only_includes = only_includes and not exclude
        if matched:
            keep = not exclude
    return (not only_includes) if keep is None else keep


def _has_docstring(obj: Any) -> bool:
    """Whether mkdocstrings finds a docstring on obj or, for a class, its members.

    Reads the object's own `__doc__`: inspect.getdoc would inherit a base class
    docstring that mkdocstrings does not show. A dataclass without a docstring
    gets a generated `Name(field, ...)` one at runtime, which does not count.
    """
    doc = (getattr(obj, "__doc__", None) or "").strip()
    if inspect.isclass(obj):
        if dataclasses.is_dataclass(obj) and doc.startswith(f"{obj.__name__}("):
            doc = ""
        return bool(doc) or any(
            _has_docstring(getattr(member, "__func__", member))
            for member in vars(obj).values()
            if inspect.isclass(member)
            or inspect.isfunction(member)
            or isinstance(member, (property, classmethod, staticmethod))
        )
    return bool(doc)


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
        self.doc_names: dict[str, set[str]] = {m: set() for m in self.modules}
        for ref in self.documented:
            parts = ref.split(".")
            if len(parts) >= 2 and parts[0] in self.doc_names:
                self.doc_names[parts[0]].update([parts[-1], ref])
        # Objects rendered through a block on their module, by identity
        self.block_members: set[tuple[str, str]] = set()
        for doc_ref in refs:
            self.block_members |= self._rendered_members(doc_ref)

    def _rendered_members(self, ref: DocReference) -> set[tuple[str, str]]:
        """Canonical keys of the public APIs a module-level ::: block renders.

        mkdocstrings expands a block pointing at a module to that module's
        members, so they need no ::: line of their own. Mirrors its selection:

        - `members: false` / `[]`: nothing.
        - `members: true` or an explicit list: those members, no further filter.
        - otherwise: members with a docstring that pass `filters` (default
          DEFAULT_FILTERS; `"public"` adds nothing here); without `__all__`,
          names imported from elsewhere are not rendered.

        Keys are `(defining_module, qualname)` so a re-export of a rendered
        object is covered while an unrelated same-named object is not.

        ponytail: options set globally in the docs config (handler defaults such
        as show_if_no_docstring, members, filters) are not read; add when a
        project relies on them.

        Args:
            ref: A ::: reference with its parsed block options.

        Returns:
            Keys of the rendered members, empty if ref is not a module.
        """
        members = ref.options.get("members")
        if members is False or members == []:
            return set()
        try:
            module = resolve_reference(ref.reference)
        except ImportError:
            return set()
        if not inspect.ismodule(module):
            return set()
        names = [api.name for api in self.code_analyzer.get_public_apis(module.__name__)]
        if isinstance(members, list):
            names = [name for name in names if name in members]
        elif members is not True:
            filters = ref.options.get("filters", DEFAULT_FILTERS)
            patterns = [f for f in filters or [] if isinstance(f, str)]
            if isinstance(filters, str):  # "public": names are already public
                patterns = []
            has_all = hasattr(module, "__all__")
            names = [
                name
                for name in names
                if _has_docstring(getattr(module, name))
                and _keep_member(name, patterns)
                and (
                    has_all
                    or getattr(getattr(module, name), "__module__", None)
                    == module.__name__
                )
            ]
        keys = (self.code_analyzer.get_canonical_key(module.__name__, n) for n in names)
        return {key for key in keys if key is not None}

    def check_api(self, api: SignatureInfo, report: DriftReport) -> None:
        """Append undocumented API to report.missing_in_docs."""
        if self.ignore_pulser_reexports and api.name in PULSER_REEXPORTS:
            return
        if _is_api_documented(api, self.documented, self.doc_names):
            return
        key = self.code_analyzer.get_canonical_key(api.module, api.name)
        if key not in self.block_members:
            report.missing_in_docs.append(f"{api.module}.{api.name}")
