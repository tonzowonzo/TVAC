"""A localhost server for review galleries that saves every vote to disk.

Serves a gallery directory, accepts `POST /vote` with `{"id", "vote"}` and
writes `votes.json` atomically after each vote; `GET /votes` returns them.
Requests must address the server as localhost (no DNS rebinding) and votes
must come from its own pages.

Usage: python -m tvac.tools.vote_server <gallery_dir> <port>
"""

import argparse
import functools
import http.server
import json
import os
import threading

VOTES_FILE = "votes.json"
MAX_BODY = 64 * 1024
LOCAL_HOSTS = ("127.0.0.1", "localhost")


class VoteHandler(http.server.SimpleHTTPRequestHandler):
    """Static files plus the two vote endpoints."""

    lock = threading.Lock()

    def __init__(self, *args, directory: str, **kwargs) -> None:
        """Serves `directory`."""
        self.votes_path = os.path.join(directory, VOTES_FILE)
        super().__init__(*args, directory=directory, **kwargs)

    def _local_host(self) -> bool:
        port = self.server.server_address[1]  # type: ignore[index]
        allowed = {f"{h}:{port}" for h in LOCAL_HOSTS}
        return self.headers.get("Host", "") in allowed

    def _same_origin(self) -> bool:
        origin = self.headers.get("Origin")
        return origin is None or origin == f"http://{self.headers['Host']}"

    def _read_votes(self) -> dict[str, str]:
        if not os.path.exists(self.votes_path):
            return {}
        with open(self.votes_path) as f:
            return json.load(f)

    def do_GET(self) -> None:  # noqa: N802
        """Returns the votes as JSON on `/votes`, else serves a file."""
        if not self._local_host():
            self.send_error(403)
            return
        if self.path != "/votes":
            super().do_GET()
            return
        with self.lock:
            body = json.dumps(self._read_votes()).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        """Records one vote on `/vote`."""
        if not (self._local_host() and self._same_origin()):
            self.send_error(403)
            return
        if self.path != "/vote":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self.send_error(411)
            return
        if not 0 < length <= MAX_BODY:
            self.send_error(413 if length > MAX_BODY else 400)
            return
        try:
            vote = json.loads(self.rfile.read(length))
            key, value = vote["id"], vote["vote"]
        except (ValueError, KeyError, TypeError):
            self.send_error(400)
            return
        if not (isinstance(key, str) and isinstance(value, str)):
            self.send_error(400)
            return
        with self.lock:
            votes = self._read_votes()
            votes[key] = value
            tmp = self.votes_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(votes, f, indent=1)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.votes_path)
        self.send_response(204)
        self.end_headers()

    def log_message(self, *args) -> None:
        """Keeps the console quiet."""


class _Server(http.server.ThreadingHTTPServer):
    request_queue_size = 64
    daemon_threads = True


def make_server(directory: str, port: int) -> http.server.ThreadingHTTPServer:
    """Builds (but does not start) a vote server bound to 127.0.0.1.

    Args:
        directory: Gallery directory; `votes.json` is written here.
        port: TCP port, or 0 for any free port.

    Returns:
        The server; call `serve_forever()`.
    """
    handler = functools.partial(VoteHandler, directory=directory)
    return _Server(("127.0.0.1", port), handler)


def main() -> None:
    """Serves a gallery until interrupted."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory")
    ap.add_argument("port", type=int)
    args = ap.parse_args()
    make_server(args.directory, args.port).serve_forever()


if __name__ == "__main__":
    main()
