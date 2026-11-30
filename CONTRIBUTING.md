# Contributing

`src/tcrp/` is the library; `scripts/` holds the command-line entry points that produce every reported number. Import boundaries between `tcrp` modules are enforced by `import-linter` (`pyproject.toml`), and `CODING_STANDARDS.md` holds the review rules.

Before opening a pull request:

```bash
make lint
make test
```

Changing a number in `paper/` also needs its check in `tests/unit/test_manuscript.py`.
