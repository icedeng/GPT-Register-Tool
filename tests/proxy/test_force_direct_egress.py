"""Direct-only egress regressions with local inputs and injected transports."""

import os
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from unittest.mock import Mock, patch

from sms_tool.accounts.account_identity import resolve_account_proxy
from sms_tool.commands.cli_dispatch import normalize_proxy_args
from sms_tool.config.runtime import force_direct, runtime_config_scope
from sms_tool.mailbox.router import mailbox_proxy_candidates, resolve_mailbox_proxy
from sms_tool.pay_link.extract_server import ExtractLinkServerConfig, extract_link_via_server
from sms_tool.payment.egress import assert_egress_countries
from sms_tool.payment.qualification import configured_qualification_proxy_pool
from sms_tool.payment.routing import PaymentRoutePlanner
from sms_tool.paypal.proxy import StageProxies, resolve_stage_proxies
from sms_tool.proxy.routing import operation_proxy_candidates, proxy_pool_for

_PROXY = "http://proxy.example.test:8080"
_CONFIG = {
    "chatgpt": {},
    "proxy": {"force_direct": True, "default": _PROXY, "pool": [_PROXY]},
    "mailbox_proxy": _PROXY,
    "mailbox_proxy_pool": [_PROXY],
    "account_health": {"use_registration_affinity": True, "proxy_pool": [_PROXY]},
    "payment_qualification": {"proxy_pool": [_PROXY]},
}


def test_direct_policy_preserves_configuration_and_blocks_explicit_and_saved_routes():
    config = deepcopy(_CONFIG)
    account = {"identity_context": {"proxy_affinity": {"host": "proxy.example.test", "port": 8080}}}

    assert proxy_pool_for(config, "browser_registration") == []
    assert operation_proxy_candidates(account, operation="promotion", explicit=_PROXY, config=config) == ()
    assert resolve_account_proxy(account, fallback_proxy=_PROXY, config=config) is None
    assert resolve_mailbox_proxy(_PROXY, config) == ""
    assert mailbox_proxy_candidates(_PROXY, config) == [""]
    assert configured_qualification_proxy_pool(config) == []
    assert config == _CONFIG


def test_direct_cli_discards_explicit_transport_and_environment_across_threads():
    args = Namespace(proxy=_PROXY, proxy_pool="", confirm_proxy=_PROXY, auto_proxy_country=True)
    with patch.dict(os.environ, {"SMS_TOOL_PROXY_POOL": _PROXY, "HTTPS_PROXY": _PROXY}):
        normalize_proxy_args(args, _CONFIG)
        assert args.proxy is args.proxy_pool is args.confirm_proxy is None
        assert not args.proxy_explicit and not args.auto_proxy_country
        assert "SMS_TOOL_PROXY_POOL" not in os.environ
        assert "HTTPS_PROXY" not in os.environ
        assert os.environ["NO_PROXY"] == "*"
        with ThreadPoolExecutor() as pool:
            assert pool.submit(force_direct).result()


def test_direct_payment_plan_does_not_probe_or_reapply_proxy_options():
    config = deepcopy(_CONFIG)
    config["protocol_payments"] = {"proxy_pool": [_PROXY]}
    probe = Mock(side_effect=AssertionError("direct routes must not probe proxies"))
    args = {"provider_proxy": _PROXY, "stage_proxies": {"approve": _PROXY}, "use_protocol_proxy_pool": True}
    plan = PaymentRoutePlanner(config, selector=probe, rotator=probe).plan("paypal", options=args, default_proxy=_PROXY)
    assert plan.proxy_for("checkout", _PROXY) == ""
    assert not any(plan.selected.values())
    assert not any(route.proxies for route in plan.routes.values())
    assert "provider_proxy" not in plan.apply_to_options(args)
    assert_egress_countries({"checkout_proxy": _PROXY, "checkout_country": "US"}, config, probe=probe)
    probe.assert_not_called()
    with runtime_config_scope(config):
        assert resolve_stage_proxies(StageProxies(checkout=_PROXY), StageProxies(approve=_PROXY)) == StageProxies()


def test_direct_egress_omits_proxy_from_remote_payload():
    transport = Mock(return_value=(200, {}))
    cfg = ExtractLinkServerConfig(api_base="https://example.test", cdk="fixture-only", pass_proxy=True)
    extract_link_via_server(
        "paypal", "test-token", proxy=_PROXY, runtime_config=_CONFIG, config=cfg, transport=transport
    )
    payload = transport.call_args.args[1]
    assert "proxy" not in payload


def test_shared_curl_transport_connects_directly_with_a_per_request_proxy(monkeypatch):
    from sms_tool.transport import http_backend

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(204)
            self.end_headers()

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            monkeypatch.setenv(http_backend.BACKEND_ENV, "curl_cffi")
            monkeypatch.setenv("HTTPS_PROXY", _PROXY)
            with runtime_config_scope(_CONFIG), http_backend.new_session(proxy=_PROXY) as session:
                response = session.get(f"http://127.0.0.1:{server.server_port}/", proxy=_PROXY, timeout=2)
            assert response.status_code == 204
        finally:
            server.shutdown()
            thread.join()
