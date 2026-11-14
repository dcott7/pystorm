# pystorm

Query, compare, summarize and plot simulation output stored in star-schema
MariaDB databases.

## Installing on an analyst machine (offline)

The analyst machines run Anaconda 2019.10 (Python 3.7) without internet access.
All of pystorm's dependencies already ship with that distribution.

1. Copy `pystorm-<version>-py3-none-any.whl` onto CD or USB.
2. On the analyst machine:

   ```
   python -m pip install --no-index pystorm-<version>-py3-none-any.whl
   ```

## Development

Use Python 3.8–3.11 for development; any install works (python.org, pyenv,
Homebrew). The pinned mypy does not run on 3.12+. Tool versions are pinned to releases that still support 3.7,
and mypy checks against Python 3.7.

```
python3.8 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt   # dev tools + pystorm (editable)

pytest                        # tests; fails below 100% line+branch coverage
mypy                          # strict type check, target Python 3.7
sphinx-build -W -b html docs/api docs/api/_build   # API docs from docstrings
python -m build --wheel       # the file that goes on the CD/USB (dist/)
```

CI (`.github/workflows/ci.yml`) runs those steps. It then installs the wheel
into a conda environment with the exact Anaconda 2019.10 package versions
(Python 3.7.4, pandas 0.25.1, pip 19.2.3, ...) and runs the tests against the
installed copy.

The local dev environment has newer pandas and numpy than the target, so the
target CI job is what catches the use of an API that is too new.
