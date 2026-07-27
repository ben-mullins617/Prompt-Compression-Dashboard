# Frontend data visualization

The frontend is a static HTML, CSS, and JavaScript visualization app served by
Vite.

## Setup

```bash
npm install
```

## Development

```bash
npm run dev
```

Open the local URL printed by Vite, typically `http://localhost:5173`.

## Production build

```bash
npm run build
npm run preview
```

The optimized files are written to `frontend/dist/`.

## Test

Start the development server in one terminal:

```bash
npm run dev
```

Then run the server check in another:

```bash
npm test
```

Playwright verifies that the home page responds successfully. The test uses
Playwright's HTTP client, so it does not require a browser download. By default
it checks `http://127.0.0.1:5173`; set `BASE_URL` to check another address.
