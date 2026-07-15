"""Warm-engine daemon transport. A persistent process loads the embedder once and
serves searches over a local Unix socket AND an optional token-gated TCP port, so a
search skips the cold model load on every call. Clients try TCP first (for a remote
engine host), then the local Unix socket, then a cold in-process search, so search
never hard-fails.

Security: the TCP listener binds a specific host (not 0.0.0.0) and every request must
carry a shared token, so reaching it needs both network access and the secret.
Read-only search only. The local Unix socket stays owner-only (mode 0600)."""
from __future__ import annotations
import json
import socket
import socketserver
import os


def request(target, req: dict, token: str | None = None, timeout: float = 5.0):
    """Send one JSON request line to `target` (a Unix path str, or a (host, port)
    tuple for TCP) and return the parsed JSON response. Adds the token to the
    request when given. Returns None on any transport failure so the caller falls
    back to the next path."""
    if token:
        req = {**req, "token": token}
    if isinstance(target, str):
        fam, addr = socket.AF_UNIX, target
    else:
        fam, addr = socket.AF_INET, tuple(target)
    try:
        with socket.socket(fam, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect(addr)
            s.sendall((json.dumps(req) + "\n").encode("utf-8"))
            buf = b""
            while b"\n" not in buf:
                chunk = s.recv(65536)
                if not chunk:
                    break
                buf += chunk
        line = buf.split(b"\n", 1)[0]
        return json.loads(line.decode("utf-8")) if line else None
    except (OSError, ValueError):
        return None


def socket_request(sock_path: str, req: dict, timeout: float = 5.0):
    """Unix-socket convenience wrapper (back-compat)."""
    return request(sock_path, req, timeout=timeout)


def make_server(addr, handle, family=socket.AF_UNIX, token: str | None = None):
    """Bind a threading socket server (Unix or TCP) that feeds each request's parsed
    JSON to handle(req) and writes json(resp). When `token` is set, a request whose
    `token` field does not match is rejected with an error and never reaches handle.
    A bad request or handler exception yields a safe error instead of crashing."""
    if family == socket.AF_UNIX:
        d = os.path.dirname(addr)
        if d:
            os.makedirs(d, exist_ok=True)
        if os.path.exists(addr):
            os.unlink(addr)

    class _Handler(socketserver.StreamRequestHandler):
        def handle(self):
            line = self.rfile.readline()
            if not line:
                return
            try:
                req = json.loads(line.decode("utf-8"))
            except ValueError:
                self.wfile.write(b'{"error":"bad request"}\n')
                return
            if token and (not isinstance(req, dict) or req.get("token") != token):
                self.wfile.write(b'{"error":"unauthorized"}\n')
                return
            try:
                resp = handle(req)
            except Exception:  # noqa: BLE001 -- one bad request must not kill the daemon
                resp = []
            self.wfile.write((json.dumps(resp) + "\n").encode("utf-8"))

    if family == socket.AF_UNIX:
        class _Server(socketserver.ThreadingUnixStreamServer):
            daemon_threads = True
            allow_reuse_address = True
        srv = _Server(addr, _Handler)
        os.chmod(addr, 0o600)
    else:
        class _Server(socketserver.ThreadingTCPServer):
            daemon_threads = True
            allow_reuse_address = True
        srv = _Server(tuple(addr), _Handler)
    return srv


def serve(unix_path: str, handle, tcp=None, token: str | None = None):
    """Serve on the owner-only Unix socket (no token, local access only) in the main
    thread. If tcp=(host, port) AND a token are given, also serve token-gated TCP on a
    background thread. A failed TCP bind is tolerated, the Unix path still serves."""
    import threading
    if tcp and token:
        try:
            tsrv = make_server(tuple(tcp), handle, family=socket.AF_INET, token=token)
            threading.Thread(target=tsrv.serve_forever, daemon=True).start()
        except OSError as e:
            print(f"brain-engine: TCP bind failed ({e}); serving unix only", flush=True)
    make_server(unix_path, handle, family=socket.AF_UNIX, token=None).serve_forever()
