# Review of the workbench setup guide change

Reviewer: Antigravity CLI (`agy`, headless), 2026-12-18. Scope: `GET /api/doctor` endpoint,
the workbench "Get connected" and missing-packages panels, and the `doc_facts.py` count fixes.
Em-dash check passed. Findings below, with what was done about each.

## Issues raised and disposition

1. **Polling hid the setup panel mid-setup.** When a poll found the bridge running but no token
   pasted yet, `pingLocalBridge` hid the panel and stopped polling, so Step 4's auto-connect
   never happened. FIXED: the token-needed and token-rejected paths now keep the panel visible
   (`setBridgeHint(true)`), polling continues, the token field is re-read on every poll, and a
   rejected token is cleared from the field so the poller cannot loop on it.
2. **Polling leaks.** Polling kept running after switching out of Local mode, started on page
   load in Browser mode (panel hidden), and could overlap itself. FIXED: `setMode` stops the
   poller when leaving Local mode, `startBridgePolling` refuses to start while the local config
   box is hidden, and an in-flight flag prevents overlapping pings.
3. **Re-check after a bridge restart always failed.** A restarted `geoai serve` prints a fresh
   token, but Re-check reused the stale one. FIXED: the button now runs `recheckBridgeDoctor()`,
   which goes through `pingLocalBridge(true)` (re-reads the token field, handles 401) before
   calling `/api/doctor` again, and the panel text tells the user to paste the new token.
   Also added `importlib.invalidate_caches()` so packages installed after the bridge started
   are seen without a restart.
4. **Unsupported-Python state quirks.** `status` now returns `unsupported_python`; the panel
   hides the fix command and its note in that state instead of telling the user to pip-install
   into the old Python, and the verbose log no longer claims "0 package(s) missing".
5. **Fix command pushed heavy or unused extras.** `terrio` is an evaluation-only spike that no
   tool imports, so the endpoint no longer lists it as missing or puts it in the fix command
   (it still appears in the full `optional` array). Bare package names kept for the rest: the
   pyproject minimums are floors that current releases satisfy; only terrio had a ceiling pin.
6. **Git prerequisite for the install command.** KEPT the README-canonical
   `git+https://` route, panel switched to `python -m pip install ...` for consistency with the
   fix command, and Step 2 now says what to do if the command fails with a git error
   (install Git from git-scm.com, run again). Step 1 notes `python3` on macOS/Linux.
7. **PowerShell `&&` in the one-line snippet.** FIXED by removing the `.cli-snippet` line
   entirely (it duplicated Steps 2-3).
8. **Package descriptions.** Corrected: `openai` powers AI features inside a few tools (the
   copilot client is stdlib), `folium` builds maps in the standalone web app, `terrio` is
   experimental and no tool needs it yet.
9. **"Nothing is uploaded to a server" overbroad.** Intro now says files stay on the machine.
10. **README stale counts.** Badge (`Tool%20Reference-150%20Tools`), "150 open-source GIS"
    and "all 150 schemas" now governed by new `doc_facts` patterns and rewritten to 161.
11. **Tests.** The endpoint test now compares `tool_count` against the live registry instead of
    a hardcoded 161, and unit tests were added for the all-installed case (`fix_command: null`,
    `status: "ok"`) and the unsupported-Python case.
12. **Copy polish.** Terminal instructions moved into Step 1, intro shortened, box title is
    "Local Python Bridge", copy buttons flash "Copied", and the deps panel gained a Dismiss
    button.

## Not adopted

- Switching the install command to the GitHub archive zip URL: the README's canonical route is
  `git+https://`, and two different install commands would confuse more than the Git note costs.
- Removing `copyBridgeCommand`: it is now the single copy handler (the old `copyCmdText` name
  was merged into it), which also keeps the analytics click tracking working.
- Removing `install_command` from the payload: adopted (field deleted).
