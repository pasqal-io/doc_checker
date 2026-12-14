# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

doc_checker - Documentation drift detection for mkdocs projects. Detects undocumented APIs, broken mkdocstrings references, invalid HTTP/local links, mkdocs.yml nav errors, undocumented parameters, and LLM-based quality issues.

## Commands

```bash
# Install
pip install -e ".[dev]"           # all dev deps (recommended)
pip install -e ".[async]"         # async link checking (aiohttp)
pip install -e ".[llm]"           # LLM quality (ollama)
pip install -e ".[llm-openai]"    # LLM quality (openai)

# Tests
pytest                            # all
pytest tests/test_checkers.py -v  # single file
pytest tests/test_checkers.py::TestDriftDetector::test_name -v  # single test
pytest -v --cov=doc_checker       # coverage

# Lint
pre-commit run --all-files
mypy src/doc_checker              # type check only

# Run
doc-checker --modules my_pkg --root .                          # all checks
doc-checker --modules my_pkg --check-basic --root .            # basic only
doc-checker --modules my_pkg --check-external-links --root .   # links only
doc-checker --modules my_pkg --check-quality --root .          # LLM quality
doc-checker --modules my_pkg --ignore-submodules my_pkg.internal --root .
doc-checker --modules my_pkg --check-basic --warn-only --root .
doc-checker --modules my_pkg --json --root .                   # JSON output
# other flags: --check-all, --ignore-pulser-reexports,
#   --llm-backend ollama|openai|anthropic, --llm-model NAME, --llm-effort LEVEL,
#   --quality-sample RATE, --quality-min-severity LEVEL, --quality-jobs N, --verbose
```

## Architecture

Source lives in `src/doc_checker/`.

```
CLI (cli.py) -> DriftDetector (checkers.py) -> checkers_folder/*.py -> DriftReport (models.py) -> formatters.py
```

Supporting modules: `utils/parsers.py` (MarkdownParser/YamlParser), `utils/code_analyzer.py`, `utils/link_checker.py`, `llm_backends.py` (OllamaBackend/OpenAIBackend/AnthropicBackend), `prompts.py` (LLM prompt templates + `ISSUES_SCHEMA`).

**Checker hierarchy** (`checkers_folder/base.py`):
- `Checker` — abstract base, `check(report)` mutates `DriftReport`
- `ApiChecker(Checker)` — iterates public APIs via `_iter_apis()`, subclasses implement `check_api()`; optional `setup()` runs once before the loop (build lookup tables / ref sets)
- `DocArtifactChecker(Checker)` — iterates doc artifacts via `collect()`, subclasses implement `validate()`

**Extracted checkers** (all in `checkers_folder/`):
- `api_coverage.py` — `ApiCoverageChecker(ApiChecker)`: missing API docs
- `references.py` — `ReferencesChecker(DocArtifactChecker)`: broken `:::` refs
- `doc_params.py` — `ParamDocsChecker(ApiChecker)`: undocumented params
- `local_links.py` — `LocalLinksChecker(DocArtifactChecker)`: broken file paths
- `docstrings_links.py` — `DocstringsLinksChecker(ApiChecker)`: broken links in docstrings
- `nav_paths.py` — `NavPathsChecker(DocArtifactChecker)`: mkdocs.yml nav validation
- `external_links.py` — `ExternalLinksChecker(DocArtifactChecker)`: HTTP link validation
- `quality.py` — `LLMQualityChecker(Checker)` + `QualityChecker`: LLM docstring quality; backend built in `__init__`; ImportError/RuntimeError (package missing, ollama down) become a skip warning in `check()`, ValueError (config) propagates. `generate_json` uses `json.loads(strict=False)` (local models emit raw newlines in strings) and rejects non-object JSON into the error dict

`DriftDetector.check_all()` orchestrates all checkers; all imported at module level in `checkers.py`.

**Key internals:**
- `CodeAnalyzer.get_all_public_apis()` discovers APIs via `pkgutil.walk_packages()`; cached by `(module, ignore_submodules)` tuple
- `MarkdownParser` uses single-pass scanning: `_ensure_scanned()` populates refs/external/local caches in one traversal
- `LinkChecker` uses async aiohttp with urllib fallback; HEAD first, GET on 405; 403/429 accepted as not broken; concurrency capped at 5
- Reference validation (`ReferencesChecker._is_valid_reference`, via module-level `resolve_reference` in `references.py`, which returns the object or raises `ImportError`; any exception at import counts as unresolvable): progressively imports dotted path — tries `importlib.import_module("a.b.c")`, then `"a.b"` + `getattr(mod, "c")`, etc.
- Module-level `:::` blocks: `MarkdownParser._block_options` parses a block's YAML body into `DocReference.options` (the `options:` mapping); like mkdocstrings the body is the contiguous lines after `:::` (a body after blank lines only if it starts with `handler:`/`options:`). `ApiCoverageChecker._rendered_members` returns canonical keys (`CodeAnalyzer.get_canonical_key`) of the members a module block renders, stored in `block_members`; `check_api` accepts an API whose key is in it, so re-export paths are covered by identity and an unrelated same-named object is not. Selection mirrors mkdocstrings-python `do_filter_objects`: `members: false`/`[]` nothing; `members: true` or an explicit list → those names with no docstring/filter rule; otherwise needs a docstring (`_has_docstring`: own `__doc__` or a documented class member, not inherited, not a dataclass's generated one), must pass `filters` (default `DEFAULT_FILTERS` = `!^_[^_]`, last-match rule in `_keep_member`, invalid regex skipped, `"public"` adds nothing) and, without `__all__`, be defined in that module. Global handler options in the docs config are NOT read. `DocstringsLinksChecker` resolves docstring links of block-rendered APIs from the page of the block on `api.module`. Discovery only walks subpackages (`is_pkg`), not plain `.py` submodules. Projects with one `:::` line per API (emulators) are unaffected
- Local link resolution order: direct relative from file dir -> `../` from docs root -> absolute from project root -> mkdocs URL-style with auto `.ipynb` extension
- `PULSER_REEXPORTS`, `IGNORE_PARAMS`, `ENUM_IGNORE_PARAMS`, `SEVERITY_RANK`, `DEFAULT_MODELS` (per-backend default model, single source for `get_backend`, `report.llm_model`, CLI help) and `VALID_EFFORTS` live in `constants.py`. `ENUM_IGNORE_PARAMS` (value, names, module, qualname, ...) is the enum functional-API machinery, dropped only for `Enum` subclasses via the `is_enum` gate in `_extract_class_signature`
- `SignatureInfo.signature` holds inspect.signature's faithful rendering (keeps `*`, keyword-only markers, full annotations), populated by both extractors; `_check_api_info` prefers it (`def <name><signature>`) over the reconstructed `parameters`/`return_annotation` form when building the prompt signature
- `OpenAIBackend` is gpt-5.x/6.x reasoning models only (default `gpt-6.1-sol`); uses Responses API (`client.responses.create`, `max_output_tokens=16384`). gpt-5.x/6.x reasoning models reject custom `temperature`, so `generate()` sends none (the `temperature` param was removed from the backend interface). OllamaBackend hardcodes `temperature=0.1`. Older non-reasoning chat models (gpt-4o etc.) are unsupported.
- `AnthropicBackend` (default `claude-opus-5-5`, `ANTHROPIC_API_KEY`): `client.messages.create` with `max_tokens=16384` and structured outputs — `output_config.format` carries `ISSUES_SCHEMA` from `prompts.py`, so responses are API-guaranteed valid JSON and the shared `generate_json()` never hits its parse fallback. No sampling params (Claude Opus 5.5 rejects them). `effort` (`low|medium|high|xhigh|max`, default `medium`) is the speed lever, threaded `--llm-effort` → `check_all(quality_effort=...)` → `LLMQualityChecker`/`QualityChecker(effort=...)` → `get_backend(..., effort=...)`. `check_all(quality_effort=None)` by default; `DriftDetector.validate_args` (static, called at the top of `check_all` and by the CLI before the key pre-flight) raises `ValueError` for effort with a non-anthropic backend or without `check_quality`, sample rate outside `(0, 1]`, unknown backend/severity. CLI maps it to `parser.error` (exit 2) and also rejects `--json --verbose` (verbose prints to stdout). Any `stop_reason` other than `end_turn` (`refusal`, `max_tokens`, `model_context_window_exceeded`, ...) returns an error-JSON string that surfaces as a critical `error` issue. `generate_json` tries `json.loads` on the raw response first and only then applies the `<think>`/fence-stripping heuristics, so a ``` inside a JSON string value is never mis-sliced. `LLMQualityChecker.__init__` validates `effort` against `VALID_EFFORTS` (like `min_severity`) so a bad value raises instead of being swallowed into a quality-skipped warning.
- `ISSUES_SCHEMA` gotchas: structured outputs require `additionalProperties: false` + full `required` lists on every object; nullable fields use `anyOf: [{type: string}, {type: null}]` — type arrays (`"type": ["string","null"]`) are NOT documented as supported. Opus 5.5 always thinks and thinking spend counts against `max_tokens`, so hard docstrings at `medium`+ effort can trip the truncation→critical-error path; `--llm-effort low` is the mitigation.
- Missing cloud API key: `LLMQualityChecker.__init__` builds the backend eagerly, so the backend's `ValueError` (names the env var) propagates out of `check_all` before any checker runs, on explicit `--check-quality`, `--check-all` and the implicit run-all path alike; the CLI prints it to stderr and exits 1 (no separate key pre-flight table). Only `ImportError`/`RuntimeError` (package missing, ollama not running) are soft skips (warning, exit 0).
- `prompts.py` has a single template, `get_combined_quality_prompt` (one LLM call per API). It requests only an `issues` array (no `score`/`summary` — those were unused) and instructs the model not to assert behavior it cannot see. Checks include input-variable alignment (params documented, names/types/defaults match, descriptions match usage) and code alignment.
- Code-vs-docstring alignment: source is fetched on demand, NOT during discovery — `get_public_apis`/`get_all_public_apis` leave `SignatureInfo.source_excerpt=None` so basic checkers pay no `inspect.getsource` cost. The quality checker calls `CodeAnalyzer.get_source_excerpt(module, name)` (public; re-imports + `getattr`, delegates to `_get_source_excerpt`) per unique API after dedup, capturing up to `MAX_SOURCE_LINES` (25) of source (classes prefer their own `__init__`); `_check_api_info` uses `api_info.source_excerpt or get_source_excerpt(...)` and forwards it as the prompt's `code_snippet`. Inherited/parent-class behavior is still a blind spot.
- `QualityChecker._check_api_info(SignatureInfo)` runs the docstring/LLM checks on one discovered API and reports the API's real module path; `check_modules_quality` is the only public entry point (no per-name lookup wrappers) and dedupes re-exports by canonical identity — `CodeAnalyzer.get_canonical_key(module, name)` returns `(defining_module, qualname)` so re-exports of the same object collapse while distinct same-named objects stay separate, falling back to the content tuple `(name, parameters, return_annotation, docstring)` when the object can't be resolved. Sampling rounds up (`max(1, math.ceil(len*rate))`) so a positive `sample_rate` always checks ≥1 API.
- `--quality-min-severity` (`suggestion`|`warning`|`critical`) filters quality issues in `LLMQualityChecker.check()` via `SEVERITY_RANK` before they reach the report, so it also affects exit code; unknown severities are always kept. Default is `critical` everywhere (CLI, `check_all`, `LLMQualityChecker`) — only the most important issues. The prompt's severity guide classifies code/docstring contradictions and mismatched/undocumented params as `critical`, and structural failures (no docstring, LLM/backend error, no public APIs) are emitted as `critical`, so both survive the filter
- `--quality-jobs N` (default `DEFAULT_QUALITY_JOBS` = 5 in `constants.py`) runs the per-API LLM calls on a `ThreadPoolExecutor` (`pool.map`, so issue order matches the sequential order; 1 worker = sequential). `LLMQualityChecker.check` calls `QualityChecker.check_modules_quality(modules)` once: one pool across all modules (no idle slots at module boundaries) and one `seen` set, so cross-module re-exports hit the LLM once. The pool is not a `with` block: on `BaseException` it does `shutdown(wait=False, cancel_futures=True)` and re-raises so a `KeyboardInterrupt` reaches `cli.main` immediately, which prints `Interrupted` and `os._exit(130)`s (a normal exit would join in-flight calls, unbounded for ollama). Everything in `_check_api_info` from `get_source_excerpt` to `generate_json` is inside one `try/except Exception` so a worker never raises out of `pool.map` (that would discard the whole run). Threaded `--quality-jobs` → `check_all(quality_jobs=...)` → `LLMQualityChecker`/`QualityChecker(max_workers=...)`; `validate_args` and `LLMQualityChecker.__init__` reject `< 1`. Sampling shrinks each module's list before the pool. Verbose per-API prints interleave under concurrency (the `Found N issues in <api>` line names its API). Cloud SDK clients use `max_retries=5` so a 429 burst from 5 parallel calls is usually absorbed. Backends are blocking SDK calls, so threads (not asyncio) are the right tool.
- A returned-but-unparseable/empty LLM response (`generate_json` puts an `error` key + empty `issues`) is surfaced by `_check_api_info` as a `critical` `error` issue instead of being silently treated as a clean API (matters for reasoning models that can exhaust `max_output_tokens` on reasoning and return empty `output_text`).
- Docs config lookup: `DriftDetector.__init__` takes the first of `CONFIG_FILES` (`properdocs.yml`, `properdocs.yaml`, `mkdocs.yml`, `mkdocs.yaml` — ProperDocs' own order; in `constants.py`) present in the root; if none exists, `check_all` adds a `report.warnings` entry (basic checks only) instead of silently skipping nav checks. Nav issues report the real file name as `location`. `YamlParser._load_nav` loads with a `SafeLoader` subclass that maps unknown tags (`!ENV`, `!!python/name:`) to None, so such configs still get nav checks; a real parse error is stored in `YamlParser.load_error` (no stdout print — would corrupt `--json`) and `NavPathsChecker.check` turns it into a `report.warnings` entry. Both warnings end with `NAV_SKIPPED` (`constants.py`), naming the `.py`-in-nav rule of `LocalLinksChecker` too
- No check flags -> runs all checks; `--check-basic` skips external/quality
- `--warn-only` always exits 0
- Notebook links: `.md` -> `.ipynb` required; `.ipynb` -> `.ipynb` forbidden

## Tests

Tests use `tmp_path` fixtures in `conftest.py` (`tmp_docs`, `sample_markdown`, `sample_notebook`, `sample_mkdocs_yml`). Each test creates isolated temp project structure with fake modules and docs. Test files mirror source modules: `test_checkers.py`, `test_parsers.py`, `test_code_analyzer.py`, `test_link_checker.py`, `test_external_links.py`, `test_llm_checker.py`, `test_llm_backends.py`, `test_prompts.py`, `test_integration.py`.

## Config

- line-length: 90 (black/ruff)
- mypy: strict (excludes tests/, ignores ollama/openai imports)
- pre-commit: black, ruff (--fix), mypy, trailing-whitespace, end-of-file-fixer
- Python >=3.11
