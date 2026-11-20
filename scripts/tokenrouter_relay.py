"""Keep the hosted API credential outside Stirrup's code-execution sandbox."""

import hmac
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx


def main():
    key_file, port_file = map(Path, sys.argv[1:])
    upstream_key = key_file.read_text().strip()
    job_auth = "Bearer " + os.environ["OPENAI_API_KEY"]
    models = {os.environ[name] for name in ("HPML_TASK_MODEL", "HPML_REFLECTION_MODEL", "HPML_FMSR_MODEL")}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if not hmac.compare_digest(self.headers.get("Authorization", ""), job_auth):
                self.send_error(401)
                return
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            try:
                length = int(self.headers["Content-Length"])
                if not 0 < length <= 16 * 1024 * 1024:
                    self.send_error(413)
                    return
                payload = json.loads(self.rfile.read(length))
                if (not isinstance(payload, dict) or not isinstance(payload.get("model"), str)
                        or payload["model"] not in models or payload.get("stream")):
                    self.send_error(400)
                    return
            except (TypeError, ValueError):
                self.send_error(400)
                return
            try:
                response = httpx.post(
                    "https://api.tokenrouter.com/v1/chat/completions",
                    headers={"Authorization": "Bearer " + upstream_key},
                    json=payload,
                    timeout=300,
                    follow_redirects=False,
                )
            except httpx.HTTPError:
                self.send_error(502, "TokenRouter request failed")
                return
            self.send_response(response.status_code)
            self.send_header("Content-Type", response.headers.get("Content-Type", "application/json"))
            if "Retry-After" in response.headers:
                self.send_header("Retry-After", response.headers["Retry-After"])
            self.send_header("Content-Length", str(len(response.content)))
            self.end_headers()
            self.wfile.write(response.content)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        port_file.write_text(str(server.server_port) + "\n")
        server.serve_forever()


if __name__ == "__main__":
    main()
