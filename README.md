# strata-stills

Takes raw(ish) still photos (raw with its JPEG, or a JPEG, HEIC or other still on its own) and makes them look their best automatically: picks the source, develops the raw, levels and straightens, finds what is in the picture, frames and crops it, labels it. Sister project of [strata-360](../strata-360) (video): same structure, libraries and build.

**Project site (GitHub Pages):** [jburnhams.github.io/strata-stills](https://jburnhams.github.io/strata-stills/) — interactive photo comparisons, held-out learning evaluation, blind preference arena, RAW processor benchmarks, and experiment index (built from `site/` and `publication/releases/latest/`).

## Quick start

```bash
uv sync                                                                  # once: .venv from uv.lock (scripts/setup_env.* also installs the torch build for the card)
./stratastills doctor                                                        # checks the environment
./stratastills scan "\\Server\Drone\20250402 - Hazelmere" --info            # the shots in a folder: raw/JPEG pairs, panoramas, videos, gimbal pitch
```

## The visual report in the browser

`./stratastills serve --host 0.0.0.0` (the default 127.0.0.1 is this machine only) serves the app on port 8361 and, once `scripts/build_report.py` has written `out/report/`, the report at `/report/` (a "Visual report" link shows in the app's header; `STRATASTILLS_REPORT` or `report_dir` in the settings file point it elsewhere). From another machine open `http://<this machine>:8361/report/`. The server has no login: use it on a trusted network only.

## Speed

A 48 MP raw is developed, levelled, resized, sharpened and written in about 15 s on an NVIDIA RTX 3060 (about 95 s on the CPU). The pixel work runs on the GPU when there is one: NVIDIA CUDA or Apple silicon (MPS); with neither it runs on the CPU, with the same result (the CPU code is the reference the GPU code is tested against). Install PyTorch with `python scripts/setup_torch.py` (it looks at the NVIDIA card, installs the newest torch the card can run - an older card such as a GTX 10xx needs torch 2.9 with CUDA 12.6, an RTX 50 needs CUDA 12.8 - repairs a clashing cuDNN and checks that it works; `setup_env` runs it). `./stratastills doctor` shows which is in use.

## Documentation

| Document | What it is |
|---|---|
| [docs/overview.md](docs/overview.md) | The design brief: goals, what the first test shoot looks like, the pipeline. |
| [docs/implementation-plan.md](docs/implementation-plan.md) | What to build next, in order. |
| [docs/progress.md](docs/progress.md) | The log of what was tried, measured and decided. |
| [AGENTS.md](AGENTS.md) | Repository conventions and commands (for people and coding agents). |

## Tests

```bash
uv sync                                 # .venv from uv.lock, with the test tooling; torch is not locked (scripts/setup_torch.py, or the CPU build as CI does: see pyproject.toml)
scripts/check                           # the one gate: lockfile, ruff, ruff format, pyright, ty, then the unit tests with coverage (--fast skips the tests, --fix applies ruff)
uv run pytest tests/unit --cov          # unit tests + coverage (CI gates on it)
uv run pytest tests/integration -n auto # CLI, pipelines and HTTP API on synthetic photos
cd web && npm run test:coverage:gate    # web tests against the coverage floors
```

See [tests/README.md](tests/README.md) for the layout and conventions. `scripts/setup_env.ps1` (Windows) and `scripts/setup_env.sh` (macOS, Linux) build the environment from scratch. CI runs on GitHub Actions (`.github/workflows/`).
