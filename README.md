# Prompt Compression Dashboard

This repository is split into two independent sections:

- [`frontend/`](frontend/) contains the Vite-based data visualization app.
- [`data-generation/`](data-generation/) is reserved for the future data
  generation pipeline and is currently empty.

## Development setup

Install the development dependencies and enable the formatting hook:

```sh
python -m pip install -r data-generation/requirements-dev.txt
npm --prefix frontend install
pre-commit install
```

The hook formats staged Python files with Ruff and frontend JavaScript, CSS,
HTML, and JSON files with Prettier. Run it across the repository at any time
with `pre-commit run --all-files`.

## Frontend

Install, run, build, and test the visualization from the frontend directory:

```bash
cd frontend
npm install
npm run dev
```

See [`frontend/README.md`](frontend/README.md) for the full command reference.

## Data generation

The `data-generation/` directory contains the Hugging Face model inference and
hidden-state extraction pipeline. See
[`data-generation/README.md`](data-generation/README.md) for setup and hardware
requirements.
