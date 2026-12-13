# Security Policy

## Reporting a Vulnerability

Please report vulnerabilities privately via GitHub security advisories. Do not open a public issue for security vulnerabilities.

**Never post API keys or `.env` contents in issues, pull requests, or anywhere public.**

## Supported Versions

Only the latest release on `main` receives security fixes.

## Threat Model

Humboldt runs tools on your machine on behalf of an LLM and, optionally, a web page. The main trust boundaries are:

| Boundary | Risk | Control |
|---|---|---|
| Browser to `geoai serve` bridge | A malicious web page, or a DNS rebinding attack, calling local tools | Exact-match CORS origin allowlist (never `*`), `Host` header validation, `Content-Type: application/json` required on POST (forces a preflight), per-run bearer token, `Access-Control-Allow-Private-Network` only for allowed origins |
| Tool arguments to the filesystem | Overwriting files outside the workspace via `export_layer` | `tool_common.safe_output_path` confines writes to the workspace (or the current directory), rejects `..` escapes and symlink escapes, and allows only data suffixes |
| Untrusted KML files | XXE and entity expansion (billion laughs) | `load_kml` rejects DOCTYPE and entity declarations and caps input size |
| Requirements files | Option injection (`--index-url`, `-r`, `-e`) and path traversal in `install_requirements.py` | Every line must be a valid requirement specifier, the file must live under the current directory, and pip is called with `--` |
| Secrets in git | Leaked API keys | `.env` is gitignored, `.env.example` is the template, gitleaks gates CI |

### The local bridge in detail

`geoai serve` binds to `127.0.0.1` by default and prints a random bearer token at startup (set `GEOAI_BRIDGE_TOKEN` to choose it, minimum 16 characters). Every endpoint except `GET /api/health` requires `Authorization: Bearer <token>`.

- Allowed browser origins: `https://humboldt.sounny.com` and the bridge's own loopback origins. Add more with `geoai serve --allow-origin http://localhost:8000`. Wildcards, paths, and `null` are refused.
- A request with a disallowed `Origin` gets `403` and no `Access-Control-Allow-Origin` header.
- A request with an unexpected `Host` header gets `403`.
- A POST that is not `application/json` gets `415`.
- Binding to a non-loopback address prints a warning: other machines on the network can then reach the port, so keep the token private.

### Filesystem writes

Tools that write files resolve relative paths inside the layer workspace (`--workspace`, `GEOAI_LAYER_DIR`) or the current directory. To allow writes anywhere, pass `--allow-paths` (`geoai`, `geoai-mcp`) or set `GEOAI_ALLOW_PATHS=1`. Only do this for trusted prompts and tools.

## Secrets Hygiene

- `.env` was tracked until this policy; it has been removed from the index and added to `.gitignore`. A full-history scan (`gitleaks git --log-opts="--all"`) found no real credentials: the only committed `.env` values were the placeholder `OPENAI_API_KEY="unused"` and a local `OPENAI_BASE_URL`. Other findings were dummy values in tests and public GBIF dataset UUIDs in recorded fixtures, which `.gitleaks.toml` allowlists.
- Git history was not rewritten.
- Run the scan yourself: `gitleaks git --config .gitleaks.toml .` and `gitleaks dir --config .gitleaks.toml .`.
- Copy `.env.example` to `.env` and put keys only there. If you ever commit a key, rotate it immediately; deleting it from a later commit does not remove it from history.
