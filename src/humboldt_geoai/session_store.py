"""Persistent and in-memory session storage for Humboldt GeoAI conversations and missions."""

from __future__ import annotations

import json
import logging
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union


_SAFE_SESSION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,127}$")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _deep_copy(obj: Any) -> Any:
    return json.loads(json.dumps(obj, ensure_ascii=False))


def _validate_session_id(session_id: str) -> str:
    sid = str(session_id or "").strip()
    if not sid or not _SAFE_SESSION_ID.fullmatch(sid):
        raise ValueError(f"Invalid session_id: {session_id!r}")
    return sid


class SessionStore:
    """Thread-safe store for GeoAI agent sessions with optional JSON disk persistence."""

    def __init__(self, workspace_dir: Optional[Union[str, Path]] = None) -> None:
        self._lock = threading.RLock()
        self._sessions: Dict[str, Dict[str, Any]] = {}
        self.workspace_dir: Optional[Path] = Path(workspace_dir) if workspace_dir else None
        self.sessions_dir: Optional[Path] = (
            self.workspace_dir / "sessions" if self.workspace_dir is not None else None
        )
        if self.sessions_dir is not None:
            self.sessions_dir.mkdir(parents=True, exist_ok=True)
            self._load_existing_from_disk()

    def _session_path(self, session_id: str) -> Optional[Path]:
        if self.sessions_dir is None:
            return None
        sid = _validate_session_id(session_id)
        return self.sessions_dir / f"{sid}.json"

    def _load_existing_from_disk(self) -> None:
        if self.sessions_dir is None or not self.sessions_dir.exists():
            return
        for path in sorted(self.sessions_dir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("session_id"), str):
                    sid = _validate_session_id(data["session_id"])
                    if "turns" not in data or not isinstance(data["turns"], list):
                        data["turns"] = []
                    if "metadata" not in data or not isinstance(data["metadata"], dict):
                        data["metadata"] = {}
                    self._sessions[sid] = data
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                logging.debug("Skipping unreadable session file %s: %s", path, exc)
                continue

    def _persist_session(self, session: Dict[str, Any]) -> None:
        if self.sessions_dir is None:
            return
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        path = self._session_path(session["session_id"])
        if path is not None:
            path.write_text(json.dumps(session, indent=2, ensure_ascii=False), encoding="utf-8")

    def _get_session_ref(self, session_id: str) -> Dict[str, Any]:
        sid = _validate_session_id(session_id)
        if sid in self._sessions:
            return self._sessions[sid]
        path = self._session_path(sid)
        if path is not None and path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("session_id") == sid:
                    self._sessions[sid] = data
                    return data
            except (OSError, json.JSONDecodeError) as exc:
                logging.debug("Unable to read session %s: %s", sid, exc)
        raise KeyError(f"Unknown session '{sid}'.")

    def create_session(self, title: str = "", metadata: Optional[Dict[str, Any]] = None) -> str:
        """Create a new session and return its unique session_id."""
        with self._lock:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            sid = f"sess_{stamp}_{uuid.uuid4().hex[:8]}"
            while sid in self._sessions:
                sid = f"sess_{stamp}_{uuid.uuid4().hex[:8]}"
            now_iso = _utc_now_iso()
            session: Dict[str, Any] = {
                "session_id": sid,
                "title": str(title or ""),
                "created_at": now_iso,
                "updated_at": now_iso,
                "metadata": _deep_copy(dict(metadata)) if isinstance(metadata, dict) else {},
                "turns": [],
            }
            self._sessions[sid] = session
            self._persist_session(session)
            return sid

    def append_turn(
        self,
        session_id: str,
        user_message: str,
        reply: str,
        trace: Optional[Sequence[Dict[str, Any]]] = None,
        created_layers: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Append a completed turn record to an existing session and persist it."""
        with self._lock:
            session = self._get_session_ref(session_id)
            now_iso = _utc_now_iso()
            turn: Dict[str, Any] = {
                "turn_index": len(session["turns"]) + 1,
                "timestamp": now_iso,
                "user_message": str(user_message or ""),
                "reply": str(reply or ""),
                "trace": _deep_copy(list(trace or [])),
                "created_layers": [str(layer) for layer in (created_layers or [])],
            }
            session["turns"].append(turn)
            session["updated_at"] = now_iso
            self._persist_session(session)
            return _deep_copy(turn)

    def list_sessions(self) -> List[Dict[str, Any]]:
        """Return compact summaries of all stored sessions, newest updated first."""
        with self._lock:
            summaries: List[Dict[str, Any]] = []
            for session in self._sessions.values():
                turns = session.get("turns") or []
                seen_layers: List[str] = []
                for turn in turns:
                    for handle in turn.get("created_layers") or []:
                        if handle not in seen_layers:
                            seen_layers.append(handle)
                summaries.append(
                    {
                        "session_id": session["session_id"],
                        "title": session.get("title", ""),
                        "created_at": session.get("created_at", ""),
                        "updated_at": session.get("updated_at", ""),
                        "turn_count": len(turns),
                        "created_layers": seen_layers,
                        "metadata": _deep_copy(session.get("metadata") or {}),
                    }
                )
            summaries.sort(
                key=lambda item: (
                    item.get("updated_at", ""),
                    item.get("created_at", ""),
                    item.get("session_id", ""),
                ),
                reverse=True,
            )
            return summaries

    def get_session(self, session_id: str) -> Dict[str, Any]:
        """Return the full session record including all turns."""
        with self._lock:
            return _deep_copy(self._get_session_ref(session_id))

    def export_markdown(self, session_id: str) -> str:
        """Render a session and all of its turns as a clean Markdown report."""
        session = self.get_session(session_id)
        heading = session.get("title") or session["session_id"]
        lines: List[str] = [
            f"# {heading}",
            "",
            f"- **Session ID:** `{session['session_id']}`",
            f"- **Created:** {session.get('created_at', '')}",
            f"- **Updated:** {session.get('updated_at', '')}",
            f"- **Turns:** {len(session.get('turns') or [])}",
        ]
        meta = session.get("metadata") or {}
        if meta:
            lines.append(f"- **Metadata:** `{json.dumps(meta, ensure_ascii=False)}`")
        lines.append("")

        turns = session.get("turns") or []
        if not turns:
            lines.append("_No turns recorded yet._")
            return "\n".join(lines).strip() + "\n"

        for turn in turns:
            idx = turn.get("turn_index", "?")
            ts = turn.get("timestamp", "")
            lines.append(f"## Turn {idx}" + (f" ({ts})" if ts else ""))
            lines.append("")
            lines.append("### User")
            lines.append("")
            lines.append(turn.get("user_message") or "")
            lines.append("")

            trace = turn.get("trace") or []
            if trace:
                lines.append("### Tool Trace")
                lines.append("")
                lines.append("| # | Tool | Status | Cached | Duration (ms) | Layer | Repairs |")
                lines.append("| --- | --- | --- | --- | --- | --- | --- |")
                for step_i, entry in enumerate(trace, start=1):
                    tool_name = str(entry.get("tool") or "")
                    status = "OK" if entry.get("ok") else "ERROR"
                    cached = "yes" if entry.get("cached") else "no"
                    ms = entry.get("ms", 0.0)
                    layer = str(entry.get("layer_handle") or "-")
                    repairs = "; ".join(str(r) for r in (entry.get("repairs") or [])) or "-"
                    repairs_safe = repairs.replace("|", "/")
                    row = (
                        f"| {step_i} | `{tool_name}` | {status} | {cached} "
                        f"| {ms} | `{layer}` | {repairs_safe} |"
                    )
                    lines.append(row)
                lines.append("")

            layers = turn.get("created_layers") or []
            if layers:
                lines.append("**Created Layers:** " + ", ".join(f"`{h}`" for h in layers))
                lines.append("")

            lines.append("### Assistant")
            lines.append("")
            lines.append(turn.get("reply") or "")
            lines.append("")

        return "\n".join(lines).strip() + "\n"
