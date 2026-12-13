# SME Credit Risk Intelligence Engine

A learning project: an end-to-end SME credit-risk modelling and decision-support platform.

**Status:** initial setup. No models have been trained and no results exist yet.

**Important:** the planned data is US SBA 7(a) lending, a proxy for, not a substitute for, UK or German SME lending. See [docs/limitations.md](docs/limitations.md).

## Setup

Requires [uv](https://docs.astral.sh/uv/). The Python version is pinned in `.python-version`.

```bash
uv sync
uv run pytest
```

See [CLAUDE.md](CLAUDE.md) for objectives, the roadmap and working rules.
