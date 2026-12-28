"""Run python nik_studio.py; Ctrl+C stops the local server."""
import argparse
import json
import sqlite3
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from nik_engine import Nik, torch


def serve(nik, database):
    temporary = False
    try:
        db = sqlite3.connect(database)
    except sqlite3.OperationalError as exc:
        if getattr(exc, "sqlite_errorcode", None) != sqlite3.SQLITE_CANTOPEN:
            raise
        print("无法打开记忆库，本次记忆仅临时保存，退出即清空。", flush=True)
        db = sqlite3.connect(":memory:")
        temporary = True
    db.execute("CREATE TABLE IF NOT EXISTS notes(id INTEGER PRIMARY KEY AUTOINCREMENT, body TEXT UNIQUE)")
    page = Path(__file__).with_name("nik_studio.html").read_bytes()

    if nik.context:
        page = page.replace(b"R2-Long", b"R2.1-Context")
    if temporary:
        page = page.replace("仅手动保存".encode(), "临时记忆，退出即清空".encode())

    def handle(req):
        op = req["op"]
        text = req.get("text", "").strip()
        if op in ("save", "search", "chat"):
            ids = nik.tokens(text)
            if op != "chat" and len(ids) > 256:
                raise ValueError("记忆和搜索词不能超过 256 Token。")
        if op == "chat":
            answer, thought = nik.chat(text, req.get("history", []), int(req.get("limit", 704)), details=True)
            return dict(answer=answer, thought=thought)
        if op == "search":
            notes = [r[0] for r in db.execute("SELECT body FROM notes ORDER BY id DESC")]
            return dict(matches=nik.search(text, notes, req["version"]))
        with db:
            if op == "save":
                db.execute("INSERT INTO notes(body) VALUES (?)", (text,))
            elif op == "delete":
                db.execute("DELETE FROM notes WHERE id=?", (int(req["id"]),))
            elif op != "list":
                raise ValueError("未知操作。")
        return dict(notes=list(db.execute("SELECT id,body FROM notes ORDER BY id DESC")), device=nik.device)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, data):
            html = isinstance(data, bytes)
            body = data if html else json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", ("text/html" if html else "application/json") + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "default-src 'none'; connect-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/" and self.headers.get("Host") == host:
                return self.reply(200, page)
            self.reply(404, {})

        def do_POST(self):
            if (self.path != "/api" or self.headers.get("Host") != host or
                    self.headers.get("Origin") != "http://" + host or
                    self.headers.get_content_type() != "application/json"):
                return self.reply(403, {})
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 262144:
                    return self.reply(413, dict(error="消息过长，请新建对话。"))
                data = handle(json.loads(self.rfile.read(size)))
            except sqlite3.IntegrityError:
                return self.reply(409, dict(error="已保存相同的记忆。"))
            except ValueError as e:
                return self.reply(400, dict(error=str(e)))
            except Exception:
                return self.reply(500, dict(error="操作失败，请检查模型文件、设备和本地存储。"))
            self.reply(200, data)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    host = f"127.0.0.1:{server.server_port}"
    return server, db, "http://" + host


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--context", action="store_true", help="Use experimental R2.1-Context")
    args = parser.parse_args()
    torch.set_num_threads(4)
    httpd, conn, url = serve(Nik(device=args.device, context=args.context), Path.home() / ".nik-studio.sqlite3")
    print("Nik Studio •", url, "• Ctrl+C 停止", flush=True)
    try:
        if not args.no_browser:
            webbrowser.open(url)
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        conn.close()
