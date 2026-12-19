# Support Signal — Frontend

The web UI for the Customer Support AI backend. It is a **Preact + Vite + TypeScript**
single-page app with no UI framework and no runtime dependencies beyond Preact
and `preact-router`.

## Pages

| Route | What it does |
| --- | --- |
| `/` | Overview of the pipeline and links to the demo |
| `/tickets` | Lists all tickets, with client-side filter by text or label |
| `/tickets/:id` | Stored intent, sentiment, and priority for one ticket |
| `/analyze` | Sends a message to `POST /tickets/analyze`; shows predictions, similar tickets, RAG answer, and sources |
| `/search` | Semantic search (`POST /tickets/search`) and grounded answers (`POST /tickets/ask`) |

## Read-only by design

The UI only calls public read/AI endpoints. It does **not** embed `API_KEY` in
the bundle, so no visitor can create, edit, or delete tickets from the browser.
Write operations stay available through Swagger UI or an authenticated client.

## Local development

Requirements: Node **20.19+** or **22.12+** (Vite 8) and npm.

```bash
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>. In development the API base URL defaults to
`http://127.0.0.1:8000`.

If PowerShell blocks `npm.ps1` with an execution-policy error, use the `.cmd`
shim instead (`npm.cmd install`, `npm.cmd run dev`).

### API URL

The base URL is resolved in `src/api.ts`:

- `VITE_API_URL` if set;
- otherwise `http://127.0.0.1:8000` in development;
- otherwise the hosted Render API.

To point the dev server at the deployed backend, create `frontend/.env.local`
(gitignored):

```env
VITE_API_URL=https://customer-support-ai-0obz.onrender.com
```

## Build

```bash
npm run build
```

This runs `tsc --noEmit` and then Vite. The production bundle is intentionally
tiny:

| Asset | Raw | Gzipped |
| --- | ---: | ---: |
| `dist/index.html` | 0.65 kB | 0.38 kB |
| `dist/assets/*.css` | 12.35 kB | 3.37 kB |
| `dist/assets/*.js` | 35.06 kB | 12.66 kB |

## Deploy on Vercel

1. **Add New → Project** in Vercel and import `azakero/customer-support-ai`.
2. Set **Root Directory** to `frontend`.
3. Framework preset **Vite**; build command `npm run build`; output `dist`.
4. Deploy.
5. Add the Vercel origin to the backend's `CORS_ORIGINS` (Render dashboard or
   `render.yaml`) so browser requests are allowed.

`vercel.json` rewrites every path to `/index.html` so client-side routes such
as `/tickets/2` work on refresh.

The free Render API sleeps after 15 minutes without traffic; the first request
from the UI can take up to a minute while it wakes up. The UI shows loading
states while requests are in flight and surfaces API errors with a retry
button.
