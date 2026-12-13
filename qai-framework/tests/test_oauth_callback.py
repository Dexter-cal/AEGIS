"""Tests for the OAuth callback receiver (focus-list item 7, v1.8.10).

`OAuthConnector.listen_for_code()` runs a short-lived localhost HTTP
listener that catches the provider redirect and returns the authorization
code. These tests drive it with a real HTTP client (urllib) against a real
bound socket -- no mocks, no fake servers.
"""
import socket
import sys
import os
import threading
import time
import unittest
import urllib.error
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import qai


def _free_port() -> int:
    """Grab a free loopback port (small race window, acceptable for tests)."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _connector(port: int) -> "qai.OAuthConnector":
    return qai.OAuthConnector(
        provider="github",
        client_id="cid",
        client_secret="csecret",
        redirect_uri="http://localhost:%d/callback" % port,
    )


def _get(url: str):
    """GET with retries until the listener is accepting.

    Returns (status, body). HTTPError statuses (400/404) are real
    responses from the listener and are returned as-is.
    """
    last_exc = None
    for _ in range(200):
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                return resp.status, resp.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8")
        except (ConnectionError, urllib.error.URLError, OSError) as e:
            last_exc = e
            time.sleep(0.02)
    raise AssertionError("listener never came up: %r" % (last_exc,))


class _ListenerRunner:
    """Run listen_for_code() on a thread and capture its result/exception."""

    def __init__(self, connector, **kwargs):
        self.out = {}
        self.thread = threading.Thread(
            target=self._run, args=(connector,), kwargs=kwargs, daemon=True)
        self.thread.start()

    def _run(self, connector, **kwargs):
        try:
            self.out["code"] = connector.listen_for_code(**kwargs)
        except BaseException as e:  # noqa: BLE001 - captured for assertions
            self.out["exc"] = e

    def join(self, timeout=10):
        self.thread.join(timeout=timeout)
        assert not self.thread.is_alive(), "listener thread did not finish"
        return self.out


class TestListenForCode(unittest.TestCase):
    def test_happy_path_returns_code(self):
        port = _free_port()
        c = _connector(port)
        runner = _ListenerRunner(c, port=port, timeout=10)
        status, body = _get(
            "http://127.0.0.1:%d/callback?code=abc123&state=s1" % port)
        out = runner.join()
        self.assertEqual(out.get("code"), "abc123")
        self.assertNotIn("exc", out)
        self.assertEqual(status, 200)
        self.assertIn("Authorization received", body)

    def test_expected_state_accepted(self):
        port = _free_port()
        c = _connector(port)
        runner = _ListenerRunner(
            c, port=port, timeout=10, expected_state="s3cret")
        status, _ = _get(
            "http://127.0.0.1:%d/callback?code=xyz&state=s3cret" % port)
        out = runner.join()
        self.assertEqual(out.get("code"), "xyz")
        self.assertEqual(status, 200)

    def test_state_mismatch_rejected_as_value_error(self):
        port = _free_port()
        c = _connector(port)
        runner = _ListenerRunner(
            c, port=port, timeout=10, expected_state="issued-state")
        status, _ = _get(
            "http://127.0.0.1:%d/callback?code=xyz&state=attacker-state" % port)
        out = runner.join()
        self.assertIsInstance(out.get("exc"), ValueError)
        self.assertIn("state", str(out["exc"]))
        self.assertIn("[WHAT]", str(out["exc"]))
        self.assertEqual(status, 400)

    def test_oauth_error_redirect_raises_runtime_error(self):
        port = _free_port()
        c = _connector(port)
        runner = _ListenerRunner(c, port=port, timeout=10)
        status, _ = _get(
            "http://127.0.0.1:%d/callback?error=access_denied"
            "&error_description=User+denied+consent" % port)
        out = runner.join()
        self.assertIsInstance(out.get("exc"), RuntimeError)
        self.assertIn("access_denied", str(out["exc"]))
        self.assertIn("User denied consent", str(out["exc"]))
        self.assertEqual(status, 400)

    def test_timeout_raises_timeout_error(self):
        port = _free_port()
        c = _connector(port)
        start = time.monotonic()
        with self.assertRaises(TimeoutError):
            c.listen_for_code(port=port, timeout=0.3)
        elapsed = time.monotonic() - start
        self.assertLess(elapsed, 5.0)
        self.assertGreaterEqual(elapsed, 0.25)

    def test_missing_port_and_no_port_in_redirect_uri(self):
        c = qai.OAuthConnector(
            provider="github", client_id="a", client_secret="b",
            redirect_uri="http://localhost/callback")  # no port
        with self.assertRaises(ValueError) as ctx:
            c.listen_for_code(timeout=1)
        self.assertIn("[WHAT]", str(ctx.exception))
        self.assertIn("port", str(ctx.exception))

    def test_derives_port_from_redirect_uri(self):
        port = _free_port()
        c = _connector(port)
        runner = _ListenerRunner(c, port=None, timeout=10)
        _get("http://127.0.0.1:%d/callback?code=derived&state=s" % port)
        out = runner.join()
        self.assertEqual(out.get("code"), "derived")

    def test_non_callback_request_is_ignored_then_callback_still_works(self):
        port = _free_port()
        c = _connector(port)
        runner = _ListenerRunner(c, port=port, timeout=10)
        status404, _ = _get("http://127.0.0.1:%d/favicon.ico" % port)
        self.assertEqual(status404, 404)
        status200, _ = _get(
            "http://127.0.0.1:%d/callback?code=after-noise" % port)
        out = runner.join()
        self.assertEqual(out.get("code"), "after-noise")
        self.assertEqual(status200, 200)

    def test_bind_conflict_raises_runtime_error(self):
        blocker = socket.socket()
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        busy_port = blocker.getsockname()[1]
        c = _connector(busy_port)
        try:
            with self.assertRaises(RuntimeError) as ctx:
                c.listen_for_code(port=busy_port, timeout=1)
            self.assertIn("[WHAT]", str(ctx.exception))
            self.assertIn(str(busy_port), str(ctx.exception))
        finally:
            blocker.close()

    def test_loopback_only_by_default(self):
        # The default host must be loopback, not 0.0.0.0 -- the
        # authorization code must not be exposed to the network.
        import inspect
        sig = inspect.signature(qai.OAuthConnector.listen_for_code)
        self.assertEqual(sig.parameters["host"].default, "127.0.0.1")

    def test_listener_shuts_down_after_callback(self):
        port = _free_port()
        c = _connector(port)
        runner = _ListenerRunner(c, port=port, timeout=10)
        _get("http://127.0.0.1:%d/callback?code=bye" % port)
        runner.join()
        # The port must be released -- a fresh bind (with SO_REUSEADDR,
        # the same flag HTTPServer itself sets) must succeed.
        probe = socket.socket()
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        finally:
            probe.close()

    def test_full_flow_shape_url_listener_exchange(self):
        # End-to-end shape: auth URL -> listener -> code -> (exchange is
        # network-dependent, so only verify the code comes out of the loop).
        port = _free_port()
        c = qai.OAuthConnector(
            provider="google", client_id="cid", client_secret="cs",
            redirect_uri="http://localhost:%d/callback" % port)
        url = c.get_auth_url(state="st4te")
        self.assertIn("response_type=code", url)
        runner = _ListenerRunner(c, port=port, timeout=10,
                                 expected_state="st4te")
        _get("http://127.0.0.1:%d/callback?code=flow-code&state=st4te" % port)
        out = runner.join()
        self.assertEqual(out.get("code"), "flow-code")


if __name__ == "__main__":
    unittest.main()
