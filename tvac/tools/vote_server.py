"""A localhost server for review galleries that saves every vote to disk.

Serves a gallery directory, accepts `POST /vote` with `{"id", "vote"}` and
writes `votes.json` atomically after each vote; `GET /votes` returns them.

Usage: python -m tvac.tools.vote_server <gallery_dir> <port>
"""

import functools
import http.server
import json
import os
import sys
import threading

VOTES_FILE = "votes.json"


class VoteHandler(http.server.SimpleHTTPRequestHandler):
    """Static files plus the two vote endpoints."""

    lock = threading.Lock()

    def __init__(self, *args, directory: str, **kwargs) -> None:
        """Serves `directory`."""
        self.votes_path = os.path.join(directory, VOTES_FILE)
        super().__init__(*args, directory=directory, **kwargs)

    def _read_votes(self) -> dict[str, str]:
        if not os.path.exists(self.votes_path):
            return {}
        with open(self.votes_path) as f:
            return json.load(f)

    def do_GET(self) -> None:  # noqa: N802
        """Returns the votes as JSON on `/votes`, else serves a file."""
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
        if self.path != "/vote":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            vote = json.loads(self.rfile.read(length))
            key, value = str(vote["id"]), str(vote["vote"])
        except (ValueError, KeyError, TypeError):
            self.send_error(400)
            return
        with self.lock:
            votes = self._read_votes()
            votes[key] = value
            tmp = self.votes_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(votes, f, indent=1)
            os.replace(tmp, self.votes_path)
        self.send_response(204)
        self.end_headers()

    def log_message(self, *args) -> None:
        """Keeps the console quiet."""


def make_server(
    directory: str, port: int, host: str = "127.0.0.1"
) -> http.server.ThreadingHTTPServer:
    """Builds (but does not start) a vote server for `directory`."""
    handler = functools.partial(VoteHandler, directory=directory)
    return http.server.ThreadingHTTPServer((host, port), handler)


if __name__ == "__main__":
    make_server(sys.argv[1], int(sys.argv[2])).serve_forever()
