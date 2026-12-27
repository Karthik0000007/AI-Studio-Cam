# Contributing

The project is in the middle of a rebuild, so please open an issue before starting work
on a feature.

## Set up

Install [uv](https://docs.astral.sh/uv/), then run:

```shell
uv sync
uv run python scripts/check.py
```

The check script runs Ruff (lint and format), mypy in strict mode and pytest. It must
pass before a change is ready.

The web interface is in `web/` and needs [Node.js](https://nodejs.org/) 22.12 or newer:

```shell
cd web
npm ci
npm run build
npm test
npx playwright install chromium
npm run e2e
```

The last command tests the whole app in a browser, with a video as the camera, so it needs the
models (`uv run aisc models fetch`). For quick changes, run `uv run aisc serve --no-browser` and
`npm run dev` side by side. All text belongs in `web/locales/`, in both languages.

If you change the API, update the types with `uv run python scripts/openapi.py` and then
`npm run types` in `web/`.

## Making a change

1. Write a failing test, then the code that makes it pass.
2. Do not weaken a test or threshold to make it pass.
3. Give every new dependency an upper version bound and commit the updated `uv.lock`.
4. Use [Conventional Commits](https://www.conventionalcommits.org/), for example
   `fix: keep the newest frame`.

## Rules for the code

- Code must work on both Windows and Ubuntu.
- `src/ai_studio_cam/domain/` imports only the standard library and numpy.
- PyTorch, Ultralytics, Lightning, Transformers and PyMongo are not runtime dependencies.
- Dependencies and models need a permissive licence such as MIT, BSD or Apache-2.0.
- Never commit camera images, audio, databases, model weights or `.env` files.

## Reporting a problem

Include your operating system, Python version, the steps to reproduce the problem, and
what you expected. Do not attach private camera images.
