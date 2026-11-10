"""Clients for a local Bitcoin Core node and an electrs (Electrum protocol) server.

Credentials are never stored in the repository. They are resolved, in order,
from the ``BITCOIND_RPC_USER``/``BITCOIND_RPC_PASSWORD`` environment variables,
``rpcuser``/``rpcpassword`` in the given ``bitcoin.conf``, or the ``.cookie``
file in the given data directory.
"""

import base64
import hashlib
import json
import os
import re
import socket
import threading
import urllib.error
import urllib.request
from decimal import Decimal


class NodeError(RuntimeError):
    pass


def load_rpc_auth(bitcoin_conf=None, datadir=None):
    user = os.environ.get("BITCOIND_RPC_USER")
    password = os.environ.get("BITCOIND_RPC_PASSWORD")
    if user and password:
        return user, password

    if bitcoin_conf and os.path.isfile(bitcoin_conf):
        with open(bitcoin_conf, encoding="utf-8") as conf_file:
            settings = dict(re.findall(r"^\s*(\w+)\s*=\s*(.*?)\s*$", conf_file.read(), re.M))
        if settings.get("rpcuser") and settings.get("rpcpassword"):
            return settings["rpcuser"], settings["rpcpassword"]
        datadir = datadir or settings.get("datadir")

    if datadir:
        cookie = os.path.join(datadir, ".cookie")
        try:
            with open(cookie, encoding="utf-8") as cookie_file:
                user, _, password = cookie_file.read().strip().partition(":")
                return user, password
        except OSError:
            pass

    raise NodeError(
        "No bitcoind RPC credentials found: set BITCOIND_RPC_USER/BITCOIND_RPC_PASSWORD, "
        "or point node.bitcoin_conf at a bitcoin.conf with rpcuser/rpcpassword"
    )


class BitcoindRPC:
    """Minimal JSON-RPC client with batching. Safe to share between threads."""

    def __init__(self, url="http://127.0.0.1:8332", auth=None, timeout=120):
        self.url = url
        self.timeout = timeout
        user, password = auth
        token = base64.b64encode(f"{user}:{password}".encode()).decode()
        self._headers = {"Authorization": f"Basic {token}", "Content-Type": "application/json"}

    def _post(self, payload):
        request = urllib.request.Request(
            self.url, json.dumps(payload).encode(), self._headers
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            # bitcoind answers RPC errors with HTTP 500 and a JSON body.
            body = exc.read()
            if not body:
                raise NodeError(f"bitcoind HTTP {exc.code}") from exc
        # parse_float=Decimal keeps BTC amounts exact for the satoshi conversion.
        return json.loads(body, parse_float=Decimal)

    def call(self, method, *params):
        response = self._post({"jsonrpc": "1.0", "id": 0, "method": method, "params": list(params)})
        if response.get("error"):
            raise NodeError(f"{method}: {response['error']}")
        return response["result"]

    def batch(self, calls):
        """Run ``[(method, params), ...]`` in one HTTP request; results keep input order."""
        if not calls:
            return []
        payload = [
            {"jsonrpc": "1.0", "id": index, "method": method, "params": list(params)}
            for index, (method, params) in enumerate(calls)
        ]
        responses = sorted(self._post(payload), key=lambda item: item["id"])
        errors = [item["error"] for item in responses if item.get("error")]
        if errors:
            raise NodeError(f"{len(errors)} batched calls failed, first: {errors[0]}")
        return [item["result"] for item in responses]


class ElectrsClient:
    """Electrum-protocol client keeping one TCP connection per thread."""

    def __init__(self, host="127.0.0.1", port=50001, timeout=120):
        self.host = host
        self.port = int(port)
        self.timeout = timeout
        self._local = threading.local()

    def _connection(self):
        connection = getattr(self._local, "connection", None)
        if connection is None:
            sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
            connection = (sock, sock.makefile("r", encoding="utf-8"))
            self._local.connection = connection
            self._local.next_id = 0
        return connection

    def close(self):
        connection = getattr(self._local, "connection", None)
        if connection is not None:
            sock, reader = connection
            reader.close()
            sock.close()
            self._local.connection = None

    def call(self, method, *params):
        sock, reader = self._connection()
        self._local.next_id += 1
        request = {"jsonrpc": "2.0", "id": self._local.next_id, "method": method, "params": list(params)}
        try:
            sock.sendall((json.dumps(request) + "\n").encode())
            line = reader.readline()
        except OSError as exc:
            # A timed-out connection may still deliver the late answer later;
            # drop it so the next call cannot read a stale response.
            self.close()
            raise NodeError(f"electrs {method} failed: {exc}") from exc
        if not line:
            self.close()
            raise NodeError(f"electrs closed the connection during {method}")
        response = json.loads(line)
        if response.get("error"):
            raise NodeError(f"electrs {method}: {response['error']}")
        return response["result"]


def script_hash(script_pub_key_hex):
    """Electrum script hash: reversed SHA-256 of the output script."""
    return hashlib.sha256(bytes.fromhex(script_pub_key_hex)).digest()[::-1].hex()
