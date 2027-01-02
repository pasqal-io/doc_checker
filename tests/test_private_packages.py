"""Discovery below public and explicitly requested private packages."""

import sys
from pathlib import Path

import pytest

from doc_checker.utils.code_analyzer import CodeAnalyzer


@pytest.fixture
def analyzer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pkg = tmp_path / "priv_pkg"
    files = {
        "": "from ._internal import shared\n__all__ = ['shared']\n",
        "_internal": "def shared(): pass\ndef helper(): pass\n",
        "_internal/tools": "def tool(): pass\n",
        "public": "def visible(): pass\n",
        "public/_detail": "def hidden(): pass\n",
    }
    for folder, code in files.items():
        path = pkg / folder
        path.mkdir(parents=True, exist_ok=True)
        (path / "__init__.py").write_text(code)
    monkeypatch.syspath_prepend(str(tmp_path))
    yield CodeAnalyzer(tmp_path)
    for name in list(sys.modules):
        if name.split(".")[0] == pkg.name:
            del sys.modules[name]


def test_private_packages_are_skipped(analyzer):
    apis, _ = analyzer.get_all_public_apis("priv_pkg")
    assert {f"{api.module}.{api.name}" for api in apis} == {
        "priv_pkg.shared",
        "priv_pkg.public.visible",
    }


def test_private_package_passed_explicitly_is_checked(analyzer):
    apis, _ = analyzer.get_all_public_apis("priv_pkg._internal")
    assert {f"{api.module}.{api.name}" for api in apis} == {
        "priv_pkg._internal.shared",
        "priv_pkg._internal.helper",
        "priv_pkg._internal.tools.tool",
    }


def test_ignore_inside_private_package_still_matches(analyzer):
    _, unmatched = analyzer.get_all_public_apis(
        "priv_pkg", {"priv_pkg._internal.tools", "priv_pkg._internal.missing"}
    )
    assert unmatched == {"priv_pkg._internal.missing"}
