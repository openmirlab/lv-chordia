"""Serve the copied JS consumer and preserve its browser receipt in that directory.

Reads: explicit disposable consumer root; exposes only localhost and named JSON POST.
"""
import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root', type=Path, default=Path.cwd())
parser.add_argument('--port', type=int, default=8814)
args = parser.parse_args()
root = args.root.resolve()

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *values, **kwargs):
        super().__init__(*values, directory=str(root), **kwargs)
    def do_POST(self):
        if self.path != '/receipt':
            self.send_error(404)
            return
        value = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        (root / 'entry-verification.json').write_text(json.dumps(value, indent=2, allow_nan=False))
        self.send_response(204)
        self.end_headers()
    def log_message(self, *values):
        pass

ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
