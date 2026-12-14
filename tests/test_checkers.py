"""Tests for checkers module."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from doc_checker.checkers import CodeAnalyzer, DriftDetector
from doc_checker.checkers_folder.api_coverage import (
    _is_api_documented,
)
from doc_checker.checkers_folder.docstrings_links import DocstringsLinksChecker
from doc_checker.checkers_folder.local_links import LocalLinksChecker
from doc_checker.checkers_folder.references import ReferencesChecker
from doc_checker.constants import ENUM_IGNORE_PARAMS, IGNORE_PARAMS
from doc_checker.models import DriftReport
from doc_checker.utils.parsers import MarkdownParser, YamlParser


@pytest.fixture
def test_project(tmp_path: Path) -> Path:
    """Create a test project structure."""
    # Create module
    module_dir = tmp_path / "test_pkg"
    module_dir.mkdir()
    init_file = module_dir / "__init__.py"
    code = '''
"""Test package."""

__all__ = ["TestClass", "test_function"]


class TestClass:
    """A test class."""

    def __init__(self, param1: int):
        """Initialize.

        Args:
            param1: First parameter
        """
        self.param1 = param1


def test_function(x: int, y: int = 10) -> int:
    """Test function.

    Args:
        x: First arg
    """
    return x + y
'''
    init_file.write_text(code)

    # Create docs
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()

    index_md = docs_dir / "index.md"
    index_md.write_text(
        """
# Documentation

::: test_pkg.TestClass

External link: [Example](https://example.com)
Local link: [Script](../script.py)
"""
    )

    # Create mkdocs.yml
    mkdocs_yml = tmp_path / "mkdocs.yml"
    mkdocs_yml.write_text(
        """
nav:
  - Home: index.md
"""
    )

    # Add to sys.path
    sys.path.insert(0, str(tmp_path))

    return tmp_path


class TestDriftDetector:
    """Test DriftDetector."""

    def test_check_api_coverage_missing(self, test_project: Path):
        detector = DriftDetector(test_project, modules=["test_pkg"])
        report = detector.check_all()

        # test_function is missing from docs
        assert "test_pkg.test_function" in report.missing_in_docs
        # TestClass is documented
        assert "test_pkg.TestClass" not in report.missing_in_docs

    def test_check_api_coverage_documented(self, test_project: Path):
        detector = DriftDetector(test_project, modules=["test_pkg"])

        # Add test_function to docs
        index_md = test_project / "docs" / "index.md"
        content = index_md.read_text()
        content += "\n::: test_pkg.test_function\n"
        index_md.write_text(content)

        report = detector.check_all()
        assert "test_pkg.test_function" not in report.missing_in_docs

    def test_check_references_valid(self, test_project: Path):
        detector = DriftDetector(test_project, modules=["test_pkg"])
        report = detector.check_all()

        # TestClass reference should be valid
        assert not any("test_pkg.TestClass" in ref for ref in report.broken_references)

    def test_check_references_invalid(self, test_project: Path):
        # Add invalid reference
        index_md = test_project / "docs" / "index.md"
        content = index_md.read_text()
        content += "\n::: test_pkg.NonExistent\n"
        index_md.write_text(content)

        detector = DriftDetector(test_project, modules=["test_pkg"])
        report = detector.check_all()

        assert any("NonExistent" in ref for ref in report.broken_references)

    def test_check_param_docs(self, test_project: Path):
        detector = DriftDetector(test_project, modules=["test_pkg"])
        report = detector.check_all()

        # test_function has undocumented param 'y'
        undoc = [u for u in report.undocumented_params if "test_function" in u["name"]]
        assert len(undoc) == 1
        assert "y" in undoc[0]["params"]

    def test_check_local_links_missing(self, test_project: Path):
        detector = DriftDetector(test_project, modules=["test_pkg"])
        report = detector.check_all()

        # ../script.py doesn't exist
        assert len(report.broken_local_links) == 1
        assert "../script.py" in report.broken_local_links[0]["path"]

    def test_check_local_links_exists(self, test_project: Path):
        # Create the script file
        script = test_project / "script.py"
        script.write_text("# Script")

        detector = DriftDetector(test_project, modules=["test_pkg"])
        report = detector.check_all()

        # Link should now be valid
        assert not any(
            "../script.py" in link["path"] for link in report.broken_local_links
        )

    def test_check_local_links_mkdocs_url_style(self, test_project: Path):
        """Test mkdocs URL-style resolution for notebook internal links."""
        # Create structure: docs/pkg/notebooks/tutorial.ipynb
        # with link ../../advanced/guide/ -> docs/pkg/advanced/guide.md
        notebooks = test_project / "docs" / "pkg" / "notebooks"
        notebooks.mkdir(parents=True)
        advanced = test_project / "docs" / "pkg" / "advanced"
        advanced.mkdir(parents=True)

        # Create notebook with mkdocs-style internal link
        nb = {"cells": [{"source": ["See [guide](../../advanced/guide/#section)\n"]}]}
        (notebooks / "tutorial.ipynb").write_text(json.dumps(nb))

        # Create target file (mkdocs resolves guide/ to guide.md)
        (advanced / "guide.md").write_text("# Guide")

        detector = DriftDetector(test_project, modules=["test_pkg"])
        report = detector.check_all()

        # Link should resolve via mkdocs URL-style (not file-style)
        assert not any("guide" in link["path"] for link in report.broken_local_links)

    def test_check_local_links_notebook_without_extension(self, test_project: Path):
        """Test notebook link to notebook without .ipynb extension."""
        # Create structure: docs/pkg_a/notebooks/source.ipynb
        # with link ../../../pkg_b/notebooks/target -> docs/pkg_b/notebooks/target.ipynb
        pkg_a = test_project / "docs" / "pkg_a" / "notebooks"
        pkg_a.mkdir(parents=True)
        pkg_b = test_project / "docs" / "pkg_b" / "notebooks"
        pkg_b.mkdir(parents=True)

        # Create notebook with link to another notebook without extension
        nb = {"cells": [{"source": ["See [other](../../../pkg_b/notebooks/target)\n"]}]}
        (pkg_a / "source.ipynb").write_text(json.dumps(nb))

        # Create target notebook
        target_nb = {"cells": [{"source": ["# Target"]}]}
        (pkg_b / "target.ipynb").write_text(json.dumps(target_nb))

        detector = DriftDetector(test_project, modules=["test_pkg"])
        report = detector.check_all()

        # Link should resolve to .ipynb file (notebooks can omit extension)
        assert not any("target" in link["path"] for link in report.broken_local_links)

    def test_check_local_links_notebook_with_extension_broken(self, test_project: Path):
        """Test notebook link WITH .ipynb extension is flagged as broken."""
        # mkdocs-jupyter uses URL-style routing, so explicit .ipynb breaks
        pkg_a = test_project / "docs" / "pkg_a" / "notebooks"
        pkg_a.mkdir(parents=True)
        pkg_b = test_project / "docs" / "pkg_b" / "notebooks"
        pkg_b.mkdir(parents=True)

        # Create notebook with link INCLUDING .ipynb extension (wrong for notebooks)
        nb = {
            "cells": [
                {"source": ["See [other](../../../pkg_b/notebooks/target.ipynb)\n"]}
            ]
        }
        (pkg_a / "source.ipynb").write_text(json.dumps(nb))

        # Create target notebook
        target_nb = {"cells": [{"source": ["# Target"]}]}
        (pkg_b / "target.ipynb").write_text(json.dumps(target_nb))

        detector = DriftDetector(test_project, modules=["test_pkg"])
        report = detector.check_all()

        # Link should be flagged - notebooks must omit .ipynb extension
        broken = [x for x in report.broken_local_links if "target.ipynb" in x["path"]]
        assert len(broken) == 1
        assert "omit .ipynb" in broken[0].get("reason", "")

    def test_check_local_links_md_to_notebook_requires_extension(
        self, test_project: Path
    ):
        """Test markdown link to notebook MUST have .ipynb extension."""
        # Create structure: docs/benchmarks/perf.md
        # with link ../notebooks/tutorial (no extension) -> should be broken
        benchmarks = test_project / "docs" / "benchmarks"
        benchmarks.mkdir(parents=True)
        notebooks = test_project / "docs" / "notebooks"
        notebooks.mkdir(parents=True)

        # Create markdown with link to notebook WITHOUT extension
        (benchmarks / "perf.md").write_text(
            "See [tutorial](../notebooks/tutorial) for details.\n"
        )

        # Create target notebook
        target_nb = {"cells": [{"source": ["# Tutorial"]}]}
        (notebooks / "tutorial.ipynb").write_text(json.dumps(target_nb))

        detector = DriftDetector(test_project, modules=["test_pkg"])
        report = detector.check_all()

        # Link should be broken - markdown files must include .ipynb extension
        assert any("tutorial" in link["path"] for link in report.broken_local_links)

    def test_check_mkdocs_paths(self, test_project: Path):
        detector = DriftDetector(test_project, modules=["test_pkg"])
        report = detector.check_all()

        # index.md exists, so no broken paths
        assert len(report.broken_mkdocs_paths) == 0

    def test_check_mkdocs_paths_broken(self, test_project: Path):
        # Add broken path to mkdocs.yml
        mkdocs_yml = test_project / "mkdocs.yml"
        content = mkdocs_yml.read_text()
        content += "  - Missing: missing.md\n"
        mkdocs_yml.write_text(content)

        detector = DriftDetector(test_project, modules=["test_pkg"])
        report = detector.check_all()

        assert len(report.broken_mkdocs_paths) == 1
        assert "missing.md" in report.broken_mkdocs_paths[0]["path"]

    def test_properdocs_yml_fallback(self, test_project: Path):
        config = test_project / "mkdocs.yml"
        config.write_text(config.read_text() + "  - Missing: missing.md\n")
        config.rename(test_project / "properdocs.yml")

        report = DriftDetector(test_project, modules=["test_pkg"]).check_all()

        assert report.broken_mkdocs_paths == [
            {"path": "missing.md", "location": "properdocs.yml"}
        ]
        assert not any("nav checks skipped" in w for w in report.warnings)

    def test_properdocs_yml_wins_over_mkdocs_yml(self, test_project: Path):
        # same precedence as ProperDocs itself
        (test_project / "properdocs.yml").write_text("nav:\n  - Missing: missing.md\n")

        report = DriftDetector(test_project, modules=["test_pkg"]).check_all()

        assert report.broken_mkdocs_paths == [
            {"path": "missing.md", "location": "properdocs.yml"}
        ]

    def test_yaml_extension_found(self, test_project: Path):
        (test_project / "mkdocs.yml").rename(test_project / "mkdocs.yaml")

        report = DriftDetector(test_project, modules=["test_pkg"]).check_all()

        assert not any("nav checks skipped" in w for w in report.warnings)

    def test_missing_config_warns(self, test_project: Path):
        (test_project / "mkdocs.yml").unlink()
        detector = DriftDetector(test_project, modules=["test_pkg"])

        report = detector.check_all()
        assert any("nav checks skipped" in w for w in report.warnings)

        # nav checks are not part of a links/quality-only run: no warning
        report = detector.check_all(skip_basic_checks=True)
        assert not any("nav checks skipped" in w for w in report.warnings)

    def test_unparseable_config_warns(self, test_project: Path, capsys):
        (test_project / "mkdocs.yml").write_text("nav: [unclosed\n")

        report = DriftDetector(test_project, modules=["test_pkg"]).check_all()

        assert any(
            "could not parse mkdocs.yml" in w and "nav checks skipped" in w
            for w in report.warnings
        )
        assert capsys.readouterr().out == ""  # stdout may carry --json

    def test_custom_yaml_tags_do_not_skip_nav(self, test_project: Path):
        (test_project / "mkdocs.yml").write_text(
            "site_url: !ENV [SITE_URL, 'x']\n"
            "markdown_extensions:\n"
            "  - pymdownx.emoji:\n"
            "      emoji_index: !!python/name:material.extensions.emoji.twemoji\n"
            "nav:\n  - Missing: missing.md\n"
        )

        report = DriftDetector(test_project, modules=["test_pkg"]).check_all()

        assert report.broken_mkdocs_paths == [
            {"path": "missing.md", "location": "mkdocs.yml"}
        ]
        assert not any("could not parse" in w for w in report.warnings)

    def test_empty_config_is_not_an_error(self, test_project: Path):
        (test_project / "mkdocs.yml").write_text("")

        report = DriftDetector(test_project, modules=["test_pkg"]).check_all()

        assert report.broken_mkdocs_paths == []
        assert not any("could not parse" in w for w in report.warnings)

    def test_ignore_pulser_reexports(self, test_project: Path):
        # Create module with Pulser re-export
        module_dir = test_project / "test_pulser"
        module_dir.mkdir()
        init_file = module_dir / "__init__.py"
        init_file.write_text('__all__ = ["Results"]\nclass Results: pass')

        detector = DriftDetector(
            test_project, modules=["test_pulser"], ignore_pulser_reexports=True
        )
        report = detector.check_all()

        # Results should be ignored
        assert "test_pulser.Results" not in report.missing_in_docs

    def test_has_issues(self, test_project: Path):
        detector = DriftDetector(test_project, modules=["test_pkg"])
        report = detector.check_all()

        # Should have issues (missing APIs, undocumented params, broken links)
        assert report.has_issues() is True

    def test_no_issues(self, tmp_path: Path):
        # Create minimal project with everything documented
        module_dir = tmp_path / "perfect_pkg"
        module_dir.mkdir()
        init_file = module_dir / "__init__.py"
        init_file.write_text('__all__ = []\n"""Perfect package."""')

        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        (docs_dir / "index.md").write_text("# Docs")

        mkdocs_yml = tmp_path / "mkdocs.yml"
        mkdocs_yml.write_text("nav:\n  - Home: index.md\n")

        sys.path.insert(0, str(tmp_path))

        detector = DriftDetector(tmp_path, modules=["perfect_pkg"])
        report = detector.check_all()

        assert report.has_issues() is False

    def test_check_api_coverage_submodule(self, test_project: Path):
        """Submodule APIs detected as missing from docs."""
        sub = test_project / "test_pkg" / "sub"
        sub.mkdir()
        (sub / "__init__.py").write_text(
            '__all__ = ["SubHelper"]\nclass SubHelper:\n    "sub helper"\n'
        )

        # Reimport so walk_packages finds the subpackage
        sys.modules.pop("test_pkg", None)
        sys.modules.pop("test_pkg.sub", None)

        detector = DriftDetector(test_project, modules=["test_pkg"])
        report = detector.check_all()

        assert "test_pkg.sub.SubHelper" in report.missing_in_docs

    def test_ignore_submodules(self, test_project: Path):
        """ignore_submodules excludes submodule APIs from coverage."""
        sub = test_project / "test_pkg" / "ignored"
        sub.mkdir()
        (sub / "__init__.py").write_text(
            '__all__ = ["Hidden"]\nclass Hidden:\n    "hidden"\n'
        )

        sys.modules.pop("test_pkg", None)
        sys.modules.pop("test_pkg.ignored", None)

        detector = DriftDetector(
            test_project,
            modules=["test_pkg"],
            ignore_submodules=["test_pkg.ignored"],
        )
        report = detector.check_all()

        assert not any("Hidden" in m for m in report.missing_in_docs)

    def test_skip_basic_checks(self, test_project: Path):
        """Test skip_basic_checks=True skips API coverage, refs, params, local links."""
        detector = DriftDetector(test_project, modules=["test_pkg"])

        # Without skip: should have issues (missing API, broken local link, etc.)
        report_full = detector.check_all()
        assert len(report_full.missing_in_docs) > 0
        assert len(report_full.broken_local_links) > 0

        # With skip: basic checks should be empty
        report_skip = detector.check_all(skip_basic_checks=True)
        assert len(report_skip.missing_in_docs) == 0
        assert len(report_skip.broken_references) == 0
        assert len(report_skip.undocumented_params) == 0
        assert len(report_skip.broken_local_links) == 0
        assert len(report_skip.broken_mkdocs_paths) == 0


class TestDocstringLocalLinks:
    """Tests for broken local links in Python docstrings."""

    def test_docstring_broken_local_link(self, tmp_path: Path):
        """Broken link in docstring detected."""
        mod = tmp_path / "link_pkg"
        mod.mkdir()
        (mod / "__init__.py").write_text(
            '__all__ = ["Foo"]\n'
            "class Foo:\n"
            '    """See [guide](../docs/missing.md) for details."""\n'
        )
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "index.md").write_text("# Docs\n::: link_pkg.Foo\n")
        (tmp_path / "mkdocs.yml").write_text("nav:\n  - Home: index.md\n")
        sys.path.insert(0, str(tmp_path))
        try:
            detector = DriftDetector(tmp_path, modules=["link_pkg"])
            report = detector.check_all()
            broken = [
                b for b in report.broken_local_links if "docstring" in b["location"]
            ]
            assert len(broken) == 1
            assert "missing.md" in broken[0]["path"]
            assert "link_pkg.Foo" in broken[0]["location"]
        finally:
            sys.modules.pop("link_pkg", None)

    def test_docstring_valid_local_link(self, tmp_path: Path):
        """Valid link in docstring not flagged."""
        mod = tmp_path / "ok_pkg"
        mod.mkdir()
        (mod / "__init__.py").write_text(
            '__all__ = ["Bar"]\n'
            "class Bar:\n"
            '    """See [guide](guide.md) for info."""\n'
        )
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "index.md").write_text("# Docs\n::: ok_pkg.Bar\n")
        (docs / "guide.md").write_text("# Guide\n")
        (tmp_path / "mkdocs.yml").write_text("nav:\n  - Home: index.md\n")
        sys.path.insert(0, str(tmp_path))
        try:
            detector = DriftDetector(tmp_path, modules=["ok_pkg"])
            report = detector.check_all()
            broken = [
                b for b in report.broken_local_links if "docstring" in b["location"]
            ]
            assert len(broken) == 0
        finally:
            sys.modules.pop("ok_pkg", None)

    def test_docstring_link_with_anchor_valid(self, tmp_path: Path):
        """Link with #fragment resolves when file exists."""
        mod = tmp_path / "anchor_pkg"
        mod.mkdir()
        (mod / "__init__.py").write_text(
            '__all__ = ["Cfg"]\n'
            "class Cfg:\n"
            '    """Check [precision](advanced/config.md#precision)."""\n'
        )
        docs = tmp_path / "docs"
        docs.mkdir()
        adv = docs / "advanced"
        adv.mkdir()
        (adv / "config.md").write_text("# Config\n## precision\n")
        (docs / "index.md").write_text("# Docs\n::: anchor_pkg.Cfg\n")
        (tmp_path / "mkdocs.yml").write_text("nav:\n  - Home: index.md\n")
        sys.path.insert(0, str(tmp_path))
        try:
            detector = DriftDetector(tmp_path, modules=["anchor_pkg"])
            report = detector.check_all()
            broken = [
                b for b in report.broken_local_links if "docstring" in b["location"]
            ]
            assert len(broken) == 0
        finally:
            sys.modules.pop("anchor_pkg", None)

    def test_docstring_link_with_anchor_broken(self, tmp_path: Path):
        """Link with #fragment flagged when file missing."""
        mod = tmp_path / "brk_pkg"
        mod.mkdir()
        (mod / "__init__.py").write_text(
            '__all__ = ["X"]\n' "class X:\n" '    """See [section](missing.md#foo)."""\n'
        )
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "index.md").write_text("# Docs\n::: brk_pkg.X\n")
        (tmp_path / "mkdocs.yml").write_text("nav:\n  - Home: index.md\n")
        sys.path.insert(0, str(tmp_path))
        try:
            detector = DriftDetector(tmp_path, modules=["brk_pkg"])
            report = detector.check_all()
            broken = [
                b for b in report.broken_local_links if "docstring" in b["location"]
            ]
            assert len(broken) == 1
            assert "missing.md#foo" in broken[0]["path"]
        finally:
            sys.modules.pop("brk_pkg", None)

    def test_docstring_link_resolves_relative_to_mkdocstrings_page(self, tmp_path: Path):
        """Link resolves relative to the ::: page, not docs root."""
        mod = tmp_path / "rel_pkg"
        mod.mkdir()
        # Docstring has relative link "advanced/config.md"
        (mod / "__init__.py").write_text(
            '__all__ = ["Cls"]\n'
            "class Cls:\n"
            '    """See [cfg](advanced/config.md)."""\n'
        )
        docs = tmp_path / "docs"
        sub = docs / "rel_pkg"
        sub.mkdir(parents=True)
        # ::: ref lives in docs/rel_pkg/api.md
        (sub / "api.md").write_text("::: rel_pkg.Cls\n")
        # Target file at docs/rel_pkg/advanced/config.md
        adv = sub / "advanced"
        adv.mkdir()
        (adv / "config.md").write_text("# Config\n")
        (docs / "index.md").write_text("# Docs\n")
        (tmp_path / "mkdocs.yml").write_text("nav:\n  - Home: index.md\n")
        sys.path.insert(0, str(tmp_path))
        try:
            detector = DriftDetector(tmp_path, modules=["rel_pkg"])
            report = detector.check_all()
            broken = [
                b for b in report.broken_local_links if "docstring" in b["location"]
            ]
            # Should NOT be flagged — resolves from api.md's dir
            assert len(broken) == 0
        finally:
            sys.modules.pop("rel_pkg", None)

    def test_docstring_link_resolves_with_reexported_api(self, tmp_path: Path):
        """Link resolves when ::: uses full path but API is re-exported.

        Simulates: ::: pkg.sub.Cls in docs/pkg/api.md, but API discovered
        as pkg.Cls via __init__.py re-export.
        """
        pkg = tmp_path / "reexp_pkg"
        pkg.mkdir()
        sub = pkg / "sub"
        sub.mkdir()
        (sub / "__init__.py").write_text(
            "class Cls:\n" '    """See [cfg](advanced/config.md)."""\n'
        )
        (pkg / "__init__.py").write_text('from .sub import Cls\n__all__ = ["Cls"]\n')
        docs = tmp_path / "docs"
        pkg_docs = docs / "reexp_pkg"
        pkg_docs.mkdir(parents=True)
        # ::: uses full submodule path
        (pkg_docs / "api.md").write_text("::: reexp_pkg.sub.Cls\n")
        adv = pkg_docs / "advanced"
        adv.mkdir()
        (adv / "config.md").write_text("# Config\n")
        (docs / "index.md").write_text("# Docs\n")
        (tmp_path / "mkdocs.yml").write_text("nav:\n  - Home: index.md\n")
        sys.path.insert(0, str(tmp_path))
        try:
            detector = DriftDetector(tmp_path, modules=["reexp_pkg"])
            report = detector.check_all()
            broken = [
                b for b in report.broken_local_links if "docstring" in b["location"]
            ]
            assert len(broken) == 0
        finally:
            sys.modules.pop("reexp_pkg", None)
            sys.modules.pop("reexp_pkg.sub", None)


class TestReferencesChecker:
    """Unit tests for ReferencesChecker."""

    def test_valid_stdlib_ref(self, tmp_path: Path):
        """Valid stdlib reference not flagged."""
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "index.md").write_text("::: json.dumps\n")

        checker = ReferencesChecker(md_parser=MarkdownParser(docs))
        report = DriftReport()
        checker.check(report)

        assert len(report.broken_references) == 0

    def test_invalid_ref(self, tmp_path: Path):
        """Nonexistent module.attr flagged as broken."""
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "index.md").write_text("::: nonexistent_pkg.Foo\n")

        checker = ReferencesChecker(md_parser=MarkdownParser(docs))
        report = DriftReport()
        checker.check(report)

        assert len(report.broken_references) == 1
        assert "nonexistent_pkg.Foo" in report.broken_references[0]

    def test_valid_nested_attr(self, tmp_path: Path):
        """Deeply nested attr (os.path.join) resolves."""
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "index.md").write_text("::: os.path.join\n")

        checker = ReferencesChecker(md_parser=MarkdownParser(docs))
        report = DriftReport()
        checker.check(report)

        assert len(report.broken_references) == 0

    def test_valid_module_invalid_attr(self, tmp_path: Path):
        """Valid module but bad attr flagged."""
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "index.md").write_text("::: os.path.nonexistent_func\n")

        checker = ReferencesChecker(md_parser=MarkdownParser(docs))
        report = DriftReport()
        checker.check(report)

        assert len(report.broken_references) == 1
        assert "nonexistent_func" in report.broken_references[0]

    def test_multiple_refs_mixed(self, tmp_path: Path):
        """Mix of valid and invalid refs reports only broken ones."""
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "api.md").write_text(
            "::: json.dumps\n\n::: fake_mod.X\n\n::: os.getcwd\n"
        )

        checker = ReferencesChecker(md_parser=MarkdownParser(docs))
        report = DriftReport()
        checker.check(report)

        assert len(report.broken_references) == 1
        assert "fake_mod.X" in report.broken_references[0]

    def test_broken_ref_includes_location(self, tmp_path: Path):
        """Broken ref message includes file path and line number."""
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "page.md").write_text("# Title\n\n::: bad.Ref\n")

        checker = ReferencesChecker(md_parser=MarkdownParser(docs))
        report = DriftReport()
        checker.check(report)

        assert len(report.broken_references) == 1
        assert "page.md" in report.broken_references[0]
        assert ":3" in report.broken_references[0]

    def test_no_refs_no_issues(self, tmp_path: Path):
        """Doc with no ::: refs produces empty report."""
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "index.md").write_text("# Just text, no refs\n")

        checker = ReferencesChecker(md_parser=MarkdownParser(docs))
        report = DriftReport()
        checker.check(report)

        assert len(report.broken_references) == 0

    def test_user_module_ref(self, tmp_path: Path):
        """Ref to a test module on sys.path resolves."""
        mod = tmp_path / "ref_pkg"
        mod.mkdir()
        (mod / "__init__.py").write_text("class Foo: pass\n")
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "api.md").write_text("::: ref_pkg.Foo\n")

        sys.path.insert(0, str(tmp_path))
        try:
            checker = ReferencesChecker(md_parser=MarkdownParser(docs))
            report = DriftReport()
            checker.check(report)

            assert len(report.broken_references) == 0
        finally:
            sys.modules.pop("ref_pkg", None)

    def test_does_not_mutate_other_report_fields(self, tmp_path: Path):
        """Only broken_references is modified."""
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "index.md").write_text("::: fake.Missing\n")

        checker = ReferencesChecker(md_parser=MarkdownParser(docs))
        report = DriftReport()
        checker.check(report)

        assert len(report.missing_in_docs) == 0
        assert len(report.broken_local_links) == 0
        assert len(report.broken_external_links) == 0
        assert len(report.undocumented_params) == 0


class TestQualityChecks:
    """Tests for LLM quality checks integration."""

    def test_check_quality_disabled_by_default(self, test_project: Path):
        """Test quality checks not run by default."""
        detector = DriftDetector(test_project, modules=["test_pkg"])
        report = detector.check_all()

        assert len(report.quality_issues) == 0

    def test_check_quality_enabled(self, test_project: Path):
        """Test quality checks run when enabled."""
        from unittest.mock import MagicMock, patch

        detector = DriftDetector(test_project, modules=["test_pkg"])

        # Mock the quality checker
        mock_checker = MagicMock()
        mock_checker.check_modules_quality.return_value = [
            MagicMock(
                api_name="test_pkg.test_function",
                severity="critical",
                category="grammar",
                message="Test issue",
                suggestion="Fix it",
                line_reference="test",
            )
        ]

        with patch(
            "doc_checker.checkers_folder.quality.QualityChecker"
        ) as mock_checker_class:
            mock_checker_class.return_value = mock_checker
            report = detector.check_all(
                check_quality=True,
                quality_backend="ollama",
                quality_model="qwen2.5:3b",
            )

        assert len(report.quality_issues) == 1
        assert report.quality_issues[0].api_name == "test_pkg.test_function"

    def test_check_quality_with_sample_rate(self, test_project: Path):
        """Test quality checks with sampling."""
        from unittest.mock import MagicMock, patch

        detector = DriftDetector(test_project, modules=["test_pkg"])

        mock_checker = MagicMock()
        mock_checker.check_modules_quality.return_value = []

        with patch(
            "doc_checker.checkers_folder.quality.QualityChecker"
        ) as mock_checker_class:
            mock_checker_class.return_value = mock_checker
            detector.check_all(check_quality=True, quality_sample_rate=0.5, verbose=True)

        # Verify sample_rate was passed
        mock_checker.check_modules_quality.assert_called_with(["test_pkg"], True, 0.5)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"quality_backend": "gpt4all"}, "Unknown quality backend"),
            ({"quality_min_severity": "info"}, "Invalid min severity"),
            ({"quality_sample_rate": 0.0}, r"sample rate must be in \(0, 1\]"),
            ({"quality_sample_rate": 1.5}, r"sample rate must be in \(0, 1\]"),
            (
                {"quality_effort": "turbo", "quality_backend": "anthropic"},
                "Invalid effort",
            ),
            ({"quality_effort": "low", "check_quality": False}, "effort requires"),
            ({"quality_effort": "low", "quality_backend": "openai"}, "anthropic backend"),
            ({"quality_jobs": 0}, "quality jobs must be >= 1"),
            ({"quality_jobs": -3}, "quality jobs must be >= 1"),
        ],
    )
    def test_check_all_rejects_invalid_quality_args(
        self, test_project: Path, kwargs: dict, match: str
    ):
        """Invalid or silently-ignored option combinations raise before any check."""
        detector = DriftDetector(test_project, modules=["test_pkg"])
        kwargs = {"check_quality": True, **kwargs}
        with pytest.raises(ValueError, match=match):
            detector.check_all(**kwargs)

    def test_check_all_passes_quality_jobs(self, test_project: Path):
        """quality_jobs reaches LLMQualityChecker as max_workers."""
        from unittest.mock import patch

        detector = DriftDetector(test_project, modules=["test_pkg"])
        with patch("doc_checker.checkers.LLMQualityChecker") as mock_cls:
            mock_cls.return_value.check.return_value = None
            detector.check_all(check_quality=True, quality_jobs=3)
        assert mock_cls.call_args.kwargs["max_workers"] == 3

    def test_check_all_effort_with_anthropic_is_valid(self, test_project: Path):
        """Effort + anthropic + check_quality passes validation, reaches the checker."""
        from unittest.mock import patch

        detector = DriftDetector(test_project, modules=["test_pkg"])
        with patch(
            "doc_checker.checkers_folder.quality.QualityChecker"
        ) as mock_checker_class:
            mock_checker_class.return_value.check_modules_quality.return_value = []
            detector.check_all(
                check_quality=True, quality_backend="anthropic", quality_effort="low"
            )
        assert mock_checker_class.call_args.kwargs["effort"] == "low"

    def test_check_quality_backend_error(self, test_project: Path):
        """Test quality checks handle backend initialization errors."""
        from unittest.mock import patch

        detector = DriftDetector(test_project, modules=["test_pkg"])

        with patch(
            "doc_checker.checkers_folder.quality.QualityChecker"
        ) as mock_checker_class:
            mock_checker_class.side_effect = RuntimeError("Ollama not running")
            report = detector.check_all(check_quality=True)

        # Should add warning, not crash
        assert len(report.warnings) > 0
        assert any("Ollama not running" in w for w in report.warnings)

    def test_quality_issues_in_has_issues(self, test_project: Path):
        """Test quality issues contribute to has_issues()."""
        from unittest.mock import MagicMock, patch

        detector = DriftDetector(test_project, modules=["test_pkg"])

        mock_checker = MagicMock()
        mock_checker.check_modules_quality.return_value = [
            MagicMock(
                api_name="test",
                severity="critical",
                category="params",
                message="Missing param",
                suggestion="Add it",
                line_reference=None,
            )
        ]

        with patch(
            "doc_checker.checkers_folder.quality.QualityChecker"
        ) as mock_checker_class:
            mock_checker_class.return_value = mock_checker
            report = detector.check_all(check_quality=True)

        assert report.has_issues() is True
        assert len(report.quality_issues) > 0


class TestHelperMethods:
    """Tests for refactored helper methods in DriftDetector."""

    def test_is_api_documented_by_short_name(self, test_project: Path):
        """Test _is_api_documented finds API by short name."""
        # detector = DriftDetector(test_project, modules=["test_pkg"])
        api = MagicMock(name="TestClass", module="test_pkg")
        api.name = "TestClass"

        documented = {"test_pkg.TestClass"}
        documented_names = {"test_pkg": {"TestClass", "test_pkg.TestClass"}}

        assert _is_api_documented(api, documented, documented_names) is True

    def test_is_api_documented_by_full_path(self, test_project: Path):
        """Test _is_api_documented finds API by full module.name path."""
        # detector = DriftDetector(test_project, modules=["test_pkg"])
        api = MagicMock(name="Helper", module="test_pkg.sub")
        api.name = "Helper"

        documented = {"test_pkg.sub.Helper"}
        documented_names = {"test_pkg": set()}

        assert _is_api_documented(api, documented, documented_names) is True

    def test_is_api_documented_by_suffix(self, test_project: Path):
        """Test _is_api_documented finds API by ref ending with .name."""
        # detector = DriftDetector(test_project, modules=["pkg"])
        api = MagicMock(name="Widget", module="pkg")
        api.name = "Widget"

        # Reference ends with .Widget but isn't exact match
        documented = {"some.other.path.Widget"}
        documented_names = {"pkg": set()}

        assert _is_api_documented(api, documented, documented_names) is True

    def test_is_api_documented_not_found(self, test_project: Path):
        """Test _is_api_documented returns False when not documented."""
        # detector = DriftDetector(test_project, modules=["test_pkg"])
        api = MagicMock(name="Missing", module="test_pkg")
        api.name = "Missing"

        documented = {"test_pkg.Other"}
        documented_names = {"test_pkg": {"Other"}}

        assert _is_api_documented(api, documented, documented_names) is False

    def test_resolve_path_direct_relative(self, tmp_path: Path):
        """Test _resolve_path finds direct relative paths."""
        # Setup: docs/page.md links to docs/other.md
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "page.md").write_text("# Page")
        (docs / "other.md").write_text("# Other")
        (tmp_path / "mkdocs.yml").write_text("nav:\n  - Home: page.md\n")

        md_parser = MarkdownParser(docs)
        yaml_parser = YamlParser(docs, tmp_path / "mkdocs.yml")
        detector_class = LocalLinksChecker(tmp_path, md_parser, yaml_parser)

        result = detector_class._resolve_path(tmp_path, docs, "other.md", ".md")

        assert result is not None
        assert result.name == "other.md"

    def test_resolve_path_dotdot_from_docs(self, tmp_path: Path):
        """Test _resolve_path resolves ../ from docs root."""
        docs = tmp_path / "docs"
        sub = docs / "sub"
        sub.mkdir(parents=True)
        (docs / "index.md").write_text("# Index")
        (sub / "page.md").write_text("# Page")
        (tmp_path / "mkdocs.yml").write_text("nav:\n  - Home: index.md\n")

        # From sub/, link to ../index.md
        md_parser = MarkdownParser(docs)
        yaml_parser = YamlParser(docs, tmp_path / "mkdocs.yml")
        detector_class = LocalLinksChecker(tmp_path, md_parser, yaml_parser)
        result = detector_class._resolve_path(tmp_path, sub, "../index.md", ".md")

        assert result is not None
        assert result.name == "index.md"

    def test_resolve_path_absolute(self, tmp_path: Path):
        """Test _resolve_path resolves absolute paths from project root."""
        docs = tmp_path / "docs"
        docs.mkdir()
        script = tmp_path / "script.py"
        script.write_text("# Script")
        (tmp_path / "mkdocs.yml").write_text("nav:\n  - Home: index.md\n")
        (docs / "index.md").write_text("# Index")

        md_parser = MarkdownParser(docs)
        yaml_parser = YamlParser(docs, tmp_path / "mkdocs.yml")
        detector_class = LocalLinksChecker(tmp_path, md_parser, yaml_parser)
        result = detector_class._resolve_path(tmp_path, docs, "/script.py", ".md")

        assert result is not None
        assert result.name == "script.py"

    def test_resolve_path_not_found(self, tmp_path: Path):
        """Test _resolve_path returns None for missing files."""
        docs = tmp_path / "docs"
        docs.mkdir()
        (tmp_path / "mkdocs.yml").write_text("nav:\n  - Home: index.md\n")
        (docs / "index.md").write_text("# Index")

        md_parser = MarkdownParser(docs)
        yaml_parser = YamlParser(docs, tmp_path / "mkdocs.yml")
        detector_class = LocalLinksChecker(tmp_path, md_parser, yaml_parser)
        result = detector_class._resolve_path(tmp_path, docs, "missing.md", ".md")

        assert result is None

    def test_resolve_ds_link_relative(self, tmp_path: Path):
        """Test _resolve_ds_link finds relative paths."""
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "guide.md").write_text("# Guide")
        (tmp_path / "mkdocs.yml").write_text("nav:\n  - Home: index.md\n")

        code_analizer = CodeAnalyzer(tmp_path)
        md_parser = MarkdownParser(docs)
        detector_class = DocstringsLinksChecker(
            code_analyzer=code_analizer,
            modules=[],
            ignore_submodules=[],
            root_path=tmp_path,
            md_parser=md_parser,
        )
        result = detector_class._resolve_ds_link("guide.md", docs, docs)

        assert result is not None
        assert result.name == "guide.md"

    def test_resolve_ds_link_dotdot(self, tmp_path: Path):
        """Test _resolve_ds_link resolves ../ from docs root."""
        docs = tmp_path / "docs"
        sub = docs / "api"
        sub.mkdir(parents=True)
        (docs / "guide.md").write_text("# Guide")
        (tmp_path / "mkdocs.yml").write_text("nav:\n  - Home: guide.md\n")

        # Link from api/ to ../guide.md
        code_analizer = CodeAnalyzer(tmp_path)
        md_parser = MarkdownParser(docs)
        detector_class = DocstringsLinksChecker(
            code_analyzer=code_analizer,
            modules=[],
            ignore_submodules=[],
            root_path=tmp_path,
            md_parser=md_parser,
        )
        result = detector_class._resolve_ds_link("../guide.md", sub, docs)

        assert result is not None
        assert result.name == "guide.md"

    def test_resolve_ds_link_not_found(self, tmp_path: Path):
        """Test _resolve_ds_link returns None for missing files."""
        docs = tmp_path / "docs"
        docs.mkdir()
        (tmp_path / "mkdocs.yml").write_text("nav:\n  - Home: index.md\n")

        code_analizer = CodeAnalyzer(tmp_path)
        md_parser = MarkdownParser(docs)
        detector_class = DocstringsLinksChecker(
            code_analyzer=code_analizer,
            modules=[],
            ignore_submodules=[],
            root_path=tmp_path,
            md_parser=md_parser,
        )

        result = detector_class._resolve_ds_link("missing.md", docs, docs)

        assert result is None

    def test_ignore_params_class_constant(self, test_project: Path):
        """Test IGNORE_PARAMS is accessible and enum machinery is separated out."""
        assert "cls" in IGNORE_PARAMS
        assert "self" not in IGNORE_PARAMS  # self not in list
        # Enum-machinery names must NOT leak into the general ignore set, or
        # real non-enum params of those names escape documentation checks.
        assert "value" in ENUM_IGNORE_PARAMS
        assert "values" in ENUM_IGNORE_PARAMS
        assert "value" not in IGNORE_PARAMS


MODULE_BLOCK_PKG = '''
"""Package documented with one module-level block."""

from {name}.types import (
    Child,
    Documented,
    MethodsOnly,
    NoDocstring,
    SomeType,
    _private,
    helper,
)

{all_line}


def local_function() -> None:
    """Defined in the package itself.

    See [the guide](guide.md).
    """
'''

MODULE_BLOCK_TYPES = '''
"""Types."""


class Documented:
    """Has a docstring."""


class Child(Documented):
    pass


class MethodsOnly:
    def method(self) -> None:
        """Only the method is documented."""


class SomeType:
    """Name ends in Type."""


class NoDocstring:
    pass


def helper() -> None:
    """A helper."""


def _private() -> None:
    """Private name, exported anyway."""
'''

MODULE_BLOCK_OTHER = '''
"""Unrelated module with a same-named function."""


def helper() -> None:
    """Not the helper of the types module."""
'''

EXPORTED = [
    "Child",
    "Documented",
    "MethodsOnly",
    "NoDocstring",
    "SomeType",
    "_private",
    "helper",
    "local_function",
]


@pytest.fixture
def block_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Return run(name, block, all_=True) -> (missing names, report).

    Builds package `name` (unique per test: sys.modules caches imports) with
    docs/api/page.md holding `block`, then runs the basic checks.
    """
    monkeypatch.syspath_prepend(str(tmp_path))

    def run(name: str, block: str, all_: bool = True):
        pkg = tmp_path / name
        (pkg / "types").mkdir(parents=True)
        all_line = f"__all__ = {EXPORTED!r}" if all_ else ""
        (pkg / "__init__.py").write_text(
            MODULE_BLOCK_PKG.format(name=name, all_line=all_line)
        )
        (pkg / "types" / "__init__.py").write_text(MODULE_BLOCK_TYPES)
        (pkg / "other").mkdir()  # discovery walks subpackages only
        (pkg / "other" / "__init__.py").write_text(MODULE_BLOCK_OTHER)
        api_dir = tmp_path / "docs" / "api"
        api_dir.mkdir(parents=True)
        (api_dir / "page.md").write_text(block.format(name=name))
        (api_dir / "guide.md").write_text("# Guide")
        (tmp_path / "mkdocs.yml").write_text("nav:\n  - API: api/page.md\n")
        report = DriftDetector(tmp_path, modules=[name]).check_all()
        missing = {e.removeprefix(f"{name}.") for e in report.missing_in_docs}
        return missing, report

    return run


class TestModuleLevelBlocks:
    """A ::: block on a module documents that module's public members (#24)."""

    def test_module_block_covers_members_and_reexport_paths(self, block_project):
        missing, _ = block_project("blk_plain", "::: {name}\n")

        # Not rendered by mkdocstrings: no own docstring (Child only inherits
        # one), or hidden by the default "!^_[^_]" filter. other.helper is a
        # different object from the rendered helper.
        assert missing == {
            "NoDocstring",
            "types.NoDocstring",
            "Child",
            "types.Child",
            "_private",
            "other.helper",
        }

    def test_members_false_covers_nothing(self, block_project):
        block = "::: {name}\n    options:\n      members: false\n"
        missing, _ = block_project("blk_off", block)

        assert {"Documented", "helper", "local_function"} <= missing

    def test_members_true_skips_docstring_and_filters(self, block_project):
        block = "::: {name}\n    options:\n      members: true\n"
        missing, _ = block_project("blk_true", block)

        assert missing == {"other.helper"}

    def test_explicit_members_list(self, block_project):
        block = "::: {name}\n    options:\n      members: [helper, NoDocstring]\n"
        missing, _ = block_project("blk_list", block)

        # listed members are rendered even without a docstring
        assert not {"helper", "NoDocstring"} & missing
        assert {"Documented", "local_function"} <= missing

    def test_explicit_members_list_without_all(self, block_project):
        block = "::: {name}\n    options:\n      members: [Documented]\n"
        missing, _ = block_project("blk_list_noall", block, all_=False)

        assert "Documented" not in missing

    def test_filters_exclude_members(self, block_project):
        block = '::: {name}\n    options:\n      filters:\n        - "!Type$"\n'
        missing, _ = block_project("blk_filter", block)

        assert "SomeType" in missing
        assert "Documented" not in missing
        assert "_private" not in missing  # block filters replace the default

    def test_invalid_filter_regex_is_skipped(self, block_project):
        block = '::: {name}\n    options:\n      filters: ["![", "!Type$"]\n'
        missing, _ = block_project("blk_badre", block)

        assert "SomeType" in missing
        assert "Documented" not in missing

    def test_without_all_imported_members_are_not_covered(self, block_project):
        missing, _ = block_project("blk_noall", "::: {name}\n", all_=False)

        # mkdocstrings does not render imported names unless __all__ lists them
        assert "local_function" not in missing
        assert "Documented" in missing

    def test_block_on_submodule(self, block_project):
        missing, _ = block_project("blk_sub", "::: {name}.types\n\nSome prose.\n")

        assert not {"types.Documented", "Documented", "MethodsOnly"} & missing
        assert "local_function" in missing

    def test_explicit_reference_still_works(self, block_project):
        missing, _ = block_project("blk_explicit", "::: {name}.helper\n")

        assert "helper" not in missing
        assert "Documented" in missing

    def test_docstring_links_resolve_from_block_page(self, block_project):
        _, report = block_project("blk_links", "::: {name}\n")

        # guide.md sits next to docs/api/page.md, which renders local_function
        assert report.broken_local_links == []

    def test_unimportable_reference_is_reported_not_raised(self, block_project):
        (Path(sys.path[0]) / "blk_boom.py").write_text("raise RuntimeError('boom')\n")
        _, report = block_project("blk_raise", "::: {name}\n\n::: blk_boom\n")

        assert any("blk_boom" in ref for ref in report.broken_references)
