"""Lightweight localhost HTTP server with RFC 7233 Byte-Range support for instant Chrome MP4 scrubbing."""

from __future__ import annotations

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import re


RANGE_RE = re.compile(r"bytes=(\d+)-(\d*)")


class RangeRequestHandler(SimpleHTTPRequestHandler):
    def send_head(self):
        path = self.translate_path(self.path)
        if os.path.isdir(path):
            return super().send_head()
        ctype = self.guess_type(path)
        try:
            f = open(path, "rb")
        except OSError:
            self.send_error(404, "File not found")
            return None
        fs = os.fstat(f.fileno())
        size = fs.st_size
        range_hdr = self.headers.get("Range")
        if range_hdr:
            m = RANGE_RE.match(range_hdr.strip())
            if m:
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
                end = min(end, size - 1)
                if start < size and start <= end:
                    self.send_response(206)
                    self.send_header("Content-type", ctype)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.send_header("Content-Length", str(end - start + 1))
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    f.seek(start)
                    self._range_remaining = end - start + 1
                    return f
        self._range_remaining = None
        self.send_response(200)
        self.send_header("Content-type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        return f

    def copyfile(self, source, outputfile):
        rem = getattr(self, "_range_remaining", None)
        if rem is None:
            return super().copyfile(source, outputfile)
        buf_sz = 65536
        while rem > 0:
            chunk = source.read(min(buf_sz, rem))
            if not chunk:
                break
            outputfile.write(chunk)
            rem -= len(chunk)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True, type=Path)
    p.add_argument("--port", type=int, default=8792)
    args = p.parse_args()
    os.chdir(args.dir.resolve(strict=True))
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), RangeRequestHandler)
    print(f"Serving {args.dir} at http://127.0.0.1:{args.port}/index.html", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
