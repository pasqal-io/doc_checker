"""Analyze Python code to extract public API signatures."""

from __future__ import annotations

import enum
import importlib
import inspect
import pkgutil
import sys
from pathlib import Path
from typing import Any

from doc_checker.constants import ENUM_IGNORE_PARAMS
from doc_checker.models import SignatureInfo

# Max lines of source sent to the LLM for code-vs-docstring alignment. Bounds
# input tokens; the docstring + signature already carry the public contract.
MAX_SOURCE_LINES = 25


class CodeAnalyzer:
    """Extract public APIs from Python modules via importlib/inspect introspection.

    Discovers classes and functions exported by a module (via __all__ or dir()),
    extracts their signatures, parameters, return types, and docstrings.
    """

    def __init__(self, root_path: Path):
        """Initialize analyzer.

        Args:
            root_path: Project root path (added to sys.path for imports).
        """
        self.root_path = root_path
        self._api_cache: dict[
            tuple[str, frozenset[str]], tuple[list[SignatureInfo], set[str]]
        ] = {}

    # def _iter_apis(self) -> Iterator[SignatureInfo]:
    #     for module in self.modules:
    #         apis, _ = self.code_analyzer.get_all_public_apis(
    #             module, self.ignore_submodules
    #         )
    #         yield from apis

    def get_public_apis(self, module_name: str) -> list[SignatureInfo]:
        """Extract all public APIs from a module.

        Uses module's __all__ if defined, otherwise falls back to non-underscore
        names from dir(). Skips __version__ and non-callable objects.

        Args:
            module_name: Fully qualified module name (e.g. "emu_mps").

        Returns:
            List of SignatureInfo for each public class/function.
        """
        try:
            module = importlib.import_module(module_name)
        except (ImportError, SyntaxError) as e:
            print(f"Warning: Could not import {module_name}: {e}")
            return []

        # Use __all__ or fallback to non-underscore names
        all_items = getattr(module, "__all__", None)
        if all_items is None:
            all_items = [name for name in dir(module) if not name.startswith("_")]

        apis: list[SignatureInfo] = []
        for name in all_items:
            if name == "__version__":
                continue
            try:
                obj = getattr(module, name)

                sig_info = self._extract_signature(name, obj, module_name)
                if sig_info:
                    apis.append(sig_info)
            except AttributeError:
                continue

        return apis

    def get_all_public_apis(
        self,
        module_name: str,
        ignore_submodules: set[str] | None = None,
    ) -> tuple[list[SignatureInfo], set[str]]:
        """Extract public APIs from a module and all its submodules.

        Uses pkgutil.walk_packages() to discover submodules, then
        calls get_public_apis() on public packages below the requested
        module. Results are cached.

        Args:
            module_name: Top-level module name (e.g. "emu_mps").
            ignore_submodules: Fully qualified submodule paths to
                skip (e.g. "emu_mps.optimatrix"). Also skips
                nested children.

        Returns:
            Tuple of (list of SignatureInfo, set of unmatched
            ignore entries).
        """
        ignore = ignore_submodules or set()
        cache_key = (module_name, frozenset(ignore))
        if cache_key in self._api_cache:
            return self._api_cache[cache_key]
        matched_ignores: set[str] = set()

        try:
            module = importlib.import_module(module_name)
        except (ImportError, SyntaxError) as e:
            print(f"Warning: Could not import {module_name}: {e}")
            return [], set()

        all_apis = list(self.get_public_apis(module_name))
        seen = {(a.module, a.name) for a in all_apis}

        pkg_path = getattr(module, "__path__", None)
        if pkg_path is None:
            return all_apis, set()

        # Filter ignore entries relevant to this module
        module_ignores = {ig for ig in ignore if ig.startswith(module_name + ".")}

        for _, submod_name, is_pkg in pkgutil.walk_packages(
            pkg_path, prefix=module_name + "."
        ):
            # Only recurse into sub-packages (dirs), not .py files
            if not is_pkg:
                continue

            # Skip ignored submodules (exact or prefix match)
            skipped = False
            for ig in module_ignores:
                if submod_name == ig or submod_name.startswith(ig + "."):
                    matched_ignores.add(ig)
                    skipped = True
                    break
            if skipped:
                continue

            # Match explicit ignores first so existing exclusions still count.
            relative = submod_name.removeprefix(module_name + ".")
            if any(part.startswith("_") for part in relative.split(".")):
                continue

            sub_apis = self.get_public_apis(submod_name)
            for api in sub_apis:
                key = (api.module, api.name)
                if key not in seen:
                    seen.add(key)
                    all_apis.append(api)

        unmatched = module_ignores - matched_ignores
        self._api_cache[cache_key] = (all_apis, unmatched)
        return all_apis, unmatched

    def _extract_signature(
        self, name: str, obj: Any, module_name: str
    ) -> SignatureInfo | None:
        """Extract signature from a Python object.

        Dispatches to class or function extraction based on object type.

        Args:
            name: Object name as exported by module.
            obj: The actual Python object (class, function, etc.).
            module_name: Parent module's fully qualified name.

        Returns:
            SignatureInfo if obj is a class/function, None otherwise.
        """
        try:
            if inspect.isclass(obj):
                return self._extract_class_signature(name, obj, module_name)
            elif inspect.isfunction(obj) or inspect.ismethod(obj):
                return self._extract_function_signature(name, obj, module_name)
        except Exception as e:
            print(f"Warning: Could not extract signature for {name}: {e}")
        return None

    @staticmethod
    def _signature(obj: Any) -> inspect.Signature:
        """inspect.signature that tolerates unresolvable annotation names.

        Python 3.14 evaluates annotations lazily, so a name imported only under
        ``TYPE_CHECKING`` raises NameError here. Fall back to the annotations
        as source strings instead of losing the whole API.
        """
        try:
            return inspect.signature(obj)
        except NameError:
            if sys.version_info >= (3, 14):
                import annotationlib

                return inspect.signature(
                    obj, annotation_format=annotationlib.Format.STRING
                )
            raise

    def _extract_class_signature(
        self, name: str, cls: type, module_name: str
    ) -> SignatureInfo:
        """Extract class signature from its __init__ method.

        For Enum subclasses the enum functional-API machinery params
        (ENUM_IGNORE_PARAMS: value, names, module, ...) are dropped, since
        they are not user-facing. Also captures a faithful ``signature``
        string via inspect.signature.

        Args:
            name: Class name.
            cls: The class object.
            module_name: Parent module's fully qualified name.

        Returns:
            SignatureInfo with kind="class", parameters from __init__ (enum
            machinery params excluded for Enum subclasses).
        """
        params: list[str] = []
        signature: str | None = None
        # Enum subclasses expose the enum machinery constructor (value, names,
        # module, qualname, ...) — not real user-facing params. Drop those.
        is_enum = issubclass(cls, enum.Enum)
        try:
            sig = self._signature(cls)
            visible = [
                p
                for p in sig.parameters.values()
                if p.name != "self" and not (is_enum and p.name in ENUM_IGNORE_PARAMS)
            ]
            params = [self._format_param(p) for p in visible]
            signature = str(sig.replace(parameters=visible))
        except (ValueError, TypeError):
            pass

        return SignatureInfo(
            name=name,
            module=module_name,
            parameters=params,
            return_annotation=None,
            docstring=inspect.getdoc(cls),
            is_public=not name.startswith("_"),
            kind="class",
            signature=signature,
        )

    def _extract_function_signature(
        self, name: str, func: Any, module_name: str
    ) -> SignatureInfo:
        """Extract function/method signature.

        Also captures a faithful ``signature`` string via inspect.signature.

        Args:
            name: Function name.
            func: The function or method object.
            module_name: Parent module's fully qualified name.

        Returns:
            SignatureInfo with kind="function", parameters excluding self/cls.
        """
        params = []
        return_ann = None
        signature: str | None = None
        try:
            sig = self._signature(func)
            params = [
                self._format_param(p)
                for p in sig.parameters.values()
                if p.name not in ("self", "cls")
            ]
            if sig.return_annotation != inspect.Signature.empty:
                return_ann = str(sig.return_annotation)
            signature = str(sig)
        except (ValueError, TypeError):
            pass

        return SignatureInfo(
            name=name,
            module=module_name,
            parameters=params,
            return_annotation=return_ann,
            docstring=inspect.getdoc(func),
            is_public=not name.startswith("_"),
            kind="function",
            signature=signature,
        )

    def get_canonical_key(self, module_name: str, name: str) -> tuple[str, str] | None:
        """Return ``(defining_module, qualname)`` identifying the underlying object.

        Re-exports of the same object (discovered via different import paths)
        resolve to the same key, so they can be collapsed, while genuinely
        distinct same-named objects get distinct keys and are not merged.
        Returns None if the object can't be resolved or lacks identity metadata,
        so callers should fall back to a content-based key.
        """
        try:
            module = importlib.import_module(module_name)
            obj = getattr(module, name)
        except (ImportError, SyntaxError, AttributeError):
            return None
        mod = getattr(obj, "__module__", None)
        qual = getattr(obj, "__qualname__", None)
        if not isinstance(mod, str) or not isinstance(qual, str):
            return None
        return (mod, qual)

    def get_source_excerpt(self, module_name: str, name: str) -> str | None:
        """Return a source excerpt for a public API, or None if unavailable.

        Resolved on demand (not during API discovery) so only callers that
        need source — currently the LLM quality checker — pay the
        ``inspect.getsource`` cost, and only for the APIs they actually use.
        """
        try:
            module = importlib.import_module(module_name)
            obj = getattr(module, name)
        except (ImportError, SyntaxError, AttributeError):
            return None
        return self._get_source_excerpt(obj)

    def _get_source_excerpt(self, obj: Any) -> str | None:
        """Return the first lines of obj's source, or None if unavailable.

        For classes, prefers the class's own ``__init__`` since documented
        parameters come from it; falls back to the class body otherwise.
        """
        target = obj
        if inspect.isclass(obj):
            init = obj.__dict__.get("__init__")
            if inspect.isfunction(init):
                target = init
        try:
            source = inspect.getsource(target)
        except (OSError, TypeError):
            return None
        lines = source.splitlines()
        excerpt = "\n".join(lines[:MAX_SOURCE_LINES])
        if len(lines) > MAX_SOURCE_LINES:
            excerpt += "\n    # ... (truncated)"
        return excerpt

    def _format_param(self, param: inspect.Parameter) -> str:
        """Format parameter for display."""
        result = param.name
        if param.annotation != inspect.Parameter.empty:
            ann = param.annotation
            result += f": {ann.__name__ if hasattr(ann, '__name__') else ann}"
        if param.default != inspect.Parameter.empty:
            result += f" = {param.default!r}"
        return result
