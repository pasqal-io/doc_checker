# How to contribute

Thanks for your interest in doc-checker!

## Issues

Search the [existing issues](https://github.com/pasqal-io/doc_checker/issues) first. For a bug, include a small example that reproduces it, the command you ran, and what you expected.

Issues labelled `help wanted` or `agent-ready` are open to everyone. For anything else, comment on the issue before you start.

## Setup

Fork the repository, then:

```shell
git clone https://github.com/<your username>/doc_checker.git
cd doc_checker
pip install -e ".[dev]"
pre-commit install
git checkout -b <branch name>
```

## Before you open a pull request

```shell
pre-commit run --all-files
mypy src/doc_checker
pytest
```

- One issue per pull request. Link it with `Fixes #<number>`.
- A bug fix needs a test that fails without the fix.
- Keep the change small and within the scope of the issue.

## AI tools and agents

AI-assisted pull requests are welcome. Say which tool you used. You are responsible for the code: check it, and be ready to answer review questions.

## Review

A maintainer reviews every pull request, and CI must pass. If there is no reply to a review for 14 days, we may close the pull request or finish it ourselves, keeping your commits.
