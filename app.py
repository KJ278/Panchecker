"""Serve the commodity prediction single-page app with Python's stdlib."""

from __future__ import annotations

from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler


if __name__ == "__main__":
    host = "0.0.0.0"
    port = 5000
    server = ThreadingHTTPServer((host, port), SimpleHTTPRequestHandler)
    print(f"Serving Commodity Prediction app at http://{host}:{port}")
    server.serve_forever()
