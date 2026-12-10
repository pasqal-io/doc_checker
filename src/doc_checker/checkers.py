"""Drift detection orchestrator.

Provides DriftDetector class that coordinates all documentation checks:
API coverage, broken references, param docs, local/external links, and
optional LLM-based quality analysis.
"""

from __future__ import annotations

from pathlib import Path

from doc_checker.checkers_folder.api_coverage import ApiCoverageChecker
from doc_checker.checkers_folder.base import Checker
from doc_checker.checkers_folder.doc_params import ParamDocsChecker
from doc_checker.checkers_folder.docstrings_links import DocstringsLinksChecker
from doc_checker.checkers_folder.external_links import ExternalLinksChecker
from doc_checker.checkers_folder.local_links import LocalLinksChecker
from doc_checker.checkers_folder.nav_paths import NavPathsChecker
from doc_checker.checkers_folder.quality import LLMQualityChecker
from doc_checker.checkers_folder.references import ReferencesChecker
from doc_checker.constants import (
    CONFIG_FILES,
    DEFAULT_MODELS,
    DEFAULT_QUALITY_JOBS,
    NAV_SKIPPED,
    SEVERITY_RANK,
    VALID_EFFORTS,
)
from doc_checker.utils.code_analyzer import CodeAnalyzer
from doc_checker.utils.link_checker import LinkChecker
from doc_checker.utils.parsers import MarkdownParser, YamlParser

from .models import DriftReport


class DriftDetector:
    """Orchestrates all doc drift checkers against a project.

    Instantiates checkers from checkers_folder/ based on flags passed
    to check_all(), runs them sequentially, and returns a DriftReport.
    """

    def __init__(
        self,
        root_path: Path,
        modules: list[str],
        ignore_pulser_reexports: bool = True,
        ignore_submodules: list[str] | None = None,
    ):
        """Initialize detector with project root and target modules.

        Args:
            root_path: Project root containing docs/ and the config file
                (first of CONFIG_FILES that exists).
            modules: Python module names to scan for public APIs.
            ignore_pulser_reexports: Skip PULSER_REEXPORTS names in coverage check.
            ignore_submodules: Submodule prefixes to exclude from analysis.
        """
        self.root_path = root_path
        self.modules = modules
        self.ignore_pulser_reexports = ignore_pulser_reexports
        self.ignore_submodules: set[str] = set(ignore_submodules or [])
        self.code_analyzer = CodeAnalyzer(root_path)
        self.md_parser = MarkdownParser(root_path / "docs")
        config_path = next(
            (root_path / name for name in CONFIG_FILES if (root_path / name).exists()),
            root_path / CONFIG_FILES[0],
        )
        self.yaml_parser = YamlParser(config_path, root_path / "docs")
        self.link_checker = LinkChecker()

    @staticmethod
    def validate_args(
        check_quality: bool = False,
        quality_backend: str = "ollama",
        quality_sample_rate: float = 1.0,
        quality_min_severity: str = "critical",
        quality_effort: str | None = None,
        quality_jobs: int = DEFAULT_QUALITY_JOBS,
    ) -> None:
        """Reject invalid or silently-ignored quality option combinations.

        Called at the start of check_all; the CLI calls it too so bad flags fail
        before any API-key pre-flight or network call.

        Raises:
            ValueError: Unknown backend/severity, sample rate outside (0, 1],
                quality_jobs < 1, or an effort given without check_quality /
                with a non-anthropic backend (effort is only honoured by the
                anthropic backend).
        """
        if quality_backend not in DEFAULT_MODELS:
            raise ValueError(
                f"Unknown quality backend {quality_backend!r}; "
                f"choose from {sorted(DEFAULT_MODELS)}"
            )
        if quality_min_severity not in SEVERITY_RANK:
            raise ValueError(
                f"Invalid min severity {quality_min_severity!r}; "
                f"choose from {sorted(SEVERITY_RANK)}"
            )
        if not 0.0 < quality_sample_rate <= 1.0:
            raise ValueError(
                f"quality sample rate must be in (0, 1], got {quality_sample_rate}"
            )
        if quality_jobs < 1:
            raise ValueError(f"quality jobs must be >= 1, got {quality_jobs}")
        if quality_effort is not None:
            if quality_effort not in VALID_EFFORTS:
                raise ValueError(
                    f"Invalid effort {quality_effort!r}; "
                    f"choose from {sorted(VALID_EFFORTS)}"
                )
            if not check_quality:
                raise ValueError("effort requires quality checks to be enabled")
            if quality_backend != "anthropic":
                raise ValueError(
                    "effort is only supported by the anthropic backend "
                    f"(got {quality_backend!r})"
                )

    def check_all(
        self,
        check_external_links: bool = False,
        check_quality: bool = False,
        quality_backend: str = "ollama",
        quality_model: str | None = None,
        quality_api_key: str | None = None,
        quality_sample_rate: float = 1.0,
        quality_min_severity: str = "critical",
        quality_effort: str | None = None,
        quality_jobs: int = DEFAULT_QUALITY_JOBS,
        verbose: bool = False,
        skip_basic_checks: bool = False,
    ) -> DriftReport:
        """Run all enabled checks and return a DriftReport.

        Basic checks (unless skip_basic_checks): API coverage, broken refs,
        param docs, local links, nav paths. Optional: external link
        validation, LLM-based docstring quality.

        Args:
            check_external_links: Validate HTTP/HTTPS links via async requests.
            check_quality: Run LLM quality analysis on docstrings.
            quality_backend: LLM backend ("ollama", "openai" or "anthropic").
            quality_model: Model name override (defaults per backend).
            quality_api_key: API key for cloud backends.
            quality_sample_rate: Fraction of APIs to check, in (0.0, 1.0].
            quality_effort: Effort level for the anthropic backend
                (low|medium|high|xhigh|max; None = backend default "medium").
                Passing it with another backend or without check_quality is an
                error, since it would be silently ignored.
            quality_min_severity: Drop quality issues below this severity
                ("suggestion", "warning", or "critical"). Default "critical"
                reports only the most important issues.
            quality_jobs: Parallel LLM calls per module (default 5; 1 = sequential).
            verbose: Print progress info.
            skip_basic_checks: Skip basic checks (for standalone link/quality runs).

        Returns:
            DriftReport with all detected issues.

        Raises:
            ValueError: See validate_args.
        """
        self.validate_args(
            check_quality,
            quality_backend,
            quality_sample_rate,
            quality_min_severity,
            quality_effort,
            quality_jobs,
        )
        report = DriftReport()
        if check_quality:
            report.llm_backend = quality_backend
            report.llm_model = quality_model or DEFAULT_MODELS.get(quality_backend)
        self._warn_unmatched_ignores(report)
        checkers: list[Checker] = []
        if not skip_basic_checks:
            if not self.yaml_parser.mkdocs_path.exists():
                report.warnings.append(
                    f"none of {', '.join(CONFIG_FILES)} found in {self.root_path}; "
                    f"{NAV_SKIPPED}"
                )
            checkers += [
                ApiCoverageChecker(
                    self.code_analyzer,
                    self.modules,
                    self.ignore_submodules,
                    self.md_parser,
                    self.ignore_pulser_reexports,
                ),
                ReferencesChecker(md_parser=self.md_parser),
                ParamDocsChecker(
                    self.code_analyzer,
                    self.modules,
                    self.ignore_submodules,
                ),
                LocalLinksChecker(
                    self.root_path,
                    self.md_parser,
                    self.yaml_parser,
                ),
                DocstringsLinksChecker(
                    self.code_analyzer,
                    self.modules,
                    self.ignore_submodules,
                    self.root_path,
                    self.md_parser,
                ),
                NavPathsChecker(self.yaml_parser),
            ]
        if check_external_links:
            checkers.append(
                ExternalLinksChecker(self.md_parser, self.link_checker, verbose)
            )
        if check_quality:
            checkers.append(
                LLMQualityChecker(
                    self.root_path,
                    self.modules,
                    self.ignore_submodules,
                    backend_type=quality_backend,
                    model=quality_model,
                    api_key=quality_api_key,
                    sample_rate=quality_sample_rate,
                    min_severity=quality_min_severity,
                    verbose=verbose,
                    effort=quality_effort or "medium",
                    max_workers=quality_jobs,
                )
            )
        for checker in checkers:
            checker.check(report)

        return report

    def _warn_unmatched_ignores(self, report: DriftReport) -> None:
        """Add warnings for --ignore-submodules entries that matched nothing."""
        if not self.ignore_submodules:
            return
        unmatched: set[str] = set()
        for module in self.modules:
            _, unmatched_in_module = self.code_analyzer.get_all_public_apis(
                module, self.ignore_submodules
            )
            unmatched |= unmatched_in_module
        for name in sorted(unmatched):
            report.warnings.append(
                f"--ignore-submodules '{name}' did not match any subpackage"
            )
