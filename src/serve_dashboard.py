"""Zero-dependency live local server for the Buck Converter Research Dashboard.

Serves D:\\KAIN CORP\\R1\\dashboard\\ on http://127.0.0.1:8765
and exposes read-only JSON API endpoints reading live from D:\\KAIN CORP\\R1:
  - GET /api/overview   : Aggregates results/*.json, results/*.csv, Daily_works/*, notebook_inbox/*
  - GET /api/files      : Lists project files across key folders with size & mtime
  - GET /api/file?path= : Reads a safe text file inside D:\\KAIN CORP\\R1
"""

import csv
import json
import mimetypes
import urllib.parse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(r"D:\KAIN CORP\R1").resolve()
DASHBOARD_DIR = ROOT / "dashboard"
PORT = 8765

ALLOWED_DIRS = [
    "Daily_works",
    "results",
    "notebook_inbox",
    "notes",
    "src",
    "data",
    "buck_drift_project",
    "figures",
    "configs",
]


def safe_read_text(p: Path, limit: int = 120_000) -> str:
    if not p.exists() or not p.is_file():
        return ""
    data = p.read_bytes()[:limit]
    return data.decode("utf-8", errors="replace")


def read_json_safe(p: Path):
    try:
        return json.loads(safe_read_text(p))
    except Exception:
        return {}


def read_csv_safe(p: Path):
    try:
        lines = safe_read_text(p).splitlines()
        return list(csv.DictReader(lines)) if lines else []
    except Exception:
        return []


def build_overview():
    res_dir = ROOT / "results"
    dw_dir = ROOT / "Daily_works"
    inbox_dir = ROOT / "notebook_inbox"

    trackers = {}
    for name in [
        "ACHIEVEMENTS.md",
        "BREAKTHROUGHS.md",
        "FAILURES_AND_FINDINGS.md",
        "HYPOTHESIS_TRACKER.md",
        "OPEN_QUESTIONS.md",
        "NEXT_ACTIONS.md",
        "WEEKLY_SUMMARY.md",
    ]:
        p = dw_dir / name
        if p.exists():
            trackers[name] = safe_read_text(p)

    inbox_notes = []
    if inbox_dir.exists():
        for p in sorted(inbox_dir.glob("*.md"), key=lambda x: x.stat().st_mtime, reverse=True):
            inbox_notes.append(
                {
                    "name": p.name,
                    "rel_path": str(p.relative_to(ROOT)).replace("\\", "/"),
                    "size": p.stat().st_size,
                    "mtime": datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
                    "content": safe_read_text(p),
                }
            )

    docx_path = dw_dir / "Research_Daily_Log.docx"
    docx_info = {
        "exists": docx_path.exists(),
        "size": docx_path.stat().st_size if docx_path.exists() else 0,
        "mtime": datetime.fromtimestamp(docx_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        if docx_path.exists()
        else None,
        "path": str(docx_path),
    }

    return {
        "project_title": "Separating Capacitor Aging from Benign Load Shifts in a DC-DC Buck Converter",
        "subtitle": "Physics-Informed Residual Neural ODEs • Live Workspace Dashboard",
        "workspace": str(ROOT),
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "docx": docx_info,
        "results": {
            "W02_final_summary": read_csv_safe(res_dir / "W02_final_summary.csv"),
            "W03_multiseed_summary": read_json_safe(res_dir / "W03_multiseed_summary.json"),
            "D01_diagnosis": read_json_safe(res_dir / "D01_diagnosis.json"),
            "D01_decoupled_ablation": read_json_safe(res_dir / "D01_decoupled_ablation.json"),
            "D01_multiseed_summary": read_json_safe(res_dir / "D01_multiseed_summary.json"),
            "D02_summary": read_json_safe(res_dir / "D02_summary.json"),
            "D02_nonideal_multiseed": read_csv_safe(res_dir / "D02_nonideal_multiseed.csv"),
        },
        "meta": read_json_safe(ROOT / "data" / "buck_week2_meta.json"),
        "hours_log": read_csv_safe(dw_dir / "hours_log.csv"),
        "trackers": trackers,
        "inbox_notes": inbox_notes,
    }


def list_files():
    out = []
    for dname in ALLOWED_DIRS:
        folder = ROOT / dname
        if not folder.exists():
            continue
        for p in sorted(folder.rglob("*")):
            if not p.is_file():
                continue
            rel = str(p.relative_to(ROOT)).replace("\\", "/")
            ext = p.suffix.lower()
            out.append(
                {
                    "folder": dname,
                    "name": p.name,
                    "rel_path": rel,
                    "ext": ext,
                    "size": p.stat().st_size,
                    "mtime": datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
                    "previewable": ext in {".md", ".txt", ".json", ".csv", ".py", ".ps1"},
                }
            )
    return out


class DashboardHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload, status=200):
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, body: bytes, content_type: str, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        # Keep stdout clean
        pass

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        route = parsed.path

        if route == "/api/overview":
            return self._send_json(build_overview())

        if route == "/api/files":
            return self._send_json({"files": list_files()})

        if route == "/api/file":
            qs = urllib.parse.parse_qs(parsed.query)
            rel = qs.get("path", [""])[0].replace("\\", "/").lstrip("/")
            target = (ROOT / rel).resolve()
            if not str(target).startswith(str(ROOT)) or not target.exists() or not target.is_file():
                return self._send_json({"error": "File not found or access denied"}, status=404)
            ext = target.suffix.lower()
            if ext not in {".md", ".txt", ".json", ".csv", ".py", ".ps1"}:
                return self._send_json(
                    {
                        "rel_path": rel,
                        "previewable": False,
                        "size": target.stat().st_size,
                        "content": f"Binary file ({ext}, {target.stat().st_size:,} bytes).\nPath: {target}",
                    }
                )
            return self._send_json(
                {
                    "rel_path": rel,
                    "previewable": True,
                    "size": target.stat().st_size,
                    "content": safe_read_text(target),
                }
            )

        # Serve static dashboard files
        if route in {"/", "/index.html"}:
            target = DASHBOARD_DIR / "index.html"
        else:
            target = (DASHBOARD_DIR / route.lstrip("/")).resolve()
            if not str(target).startswith(str(DASHBOARD_DIR.resolve())):
                return self._send_json({"error": "Forbidden"}, status=403)

        if target.exists() and target.is_file():
            ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
            return self._send_bytes(target.read_bytes(), ctype)

        return self._send_json({"error": "Not found"}, status=404)


def main():
    DASHBOARD_DIR.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", PORT), DashboardHandler)
    print(f"Buck Converter Research Dashboard running at http://127.0.0.1:{PORT}")
    print(f"Serving live data from: {ROOT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server.")
        server.server_close()


if __name__ == "__main__":
    main()
