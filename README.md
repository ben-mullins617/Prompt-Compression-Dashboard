# Prompt Compression Dashboard

This repository is split into two independent sections:

- [`frontend/`](frontend/) contains the Vite-based data visualization app.
- [`data-generation/`](data-generation/) is reserved for the future data
  generation pipeline and is currently empty.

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
