import json
import threading
import urllib.error
import urllib.request

import pytest

from tvac.tools import vote_server


@pytest.fixture
def server(tmp_path):
    (tmp_path / "index.html").write_text("<p>gallery</p>")
    srv = vote_server.make_server(str(tmp_path), 0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", tmp_path
    srv.shutdown()


def _post(url, body):
    req = urllib.request.Request(url, data=body, method="POST")
    return urllib.request.urlopen(req)


def test_votes_round_trip_to_disk(server):
    url, root = server
    _post(f"{url}/vote", json.dumps({"id": "c01", "vote": "animal"}).encode())
    _post(f"{url}/vote", json.dumps({"id": "c02", "vote": "partial"}).encode())
    _post(f"{url}/vote", json.dumps({"id": "c01", "vote": "unsure"}).encode())
    expected = {"c01": "unsure", "c02": "partial"}
    assert json.loads((root / "votes.json").read_text()) == expected
    assert json.load(urllib.request.urlopen(f"{url}/votes")) == expected


def test_serves_the_gallery(server):
    url, _ = server
    assert b"gallery" in urllib.request.urlopen(f"{url}/index.html").read()


@pytest.mark.parametrize(
    ("path", "body", "code"),
    [
        ("/other", b"{}", 404),
        ("/vote", b"not json", 400),
        ("/vote", b"{}", 400),
    ],
)
def test_rejects_bad_requests(server, path, body, code):
    url, root = server
    with pytest.raises(urllib.error.HTTPError) as err:
        _post(url + path, body)
    assert err.value.code == code
    assert not (root / "votes.json").exists()
