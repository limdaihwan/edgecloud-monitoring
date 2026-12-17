import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
import pytest
from v2h_edgecloud.dashboard.server import Handler, api_selftest, api_outage, api_operation, api_fault


@pytest.fixture(scope='module')
def server():
    httpd = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True); t.start()
    yield f'http://127.0.0.1:{httpd.server_address[1]}'
    httpd.shutdown()


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(req, timeout=120).read())


def test_page_and_info(server):
    html = urllib.request.urlopen(server + '/').read().decode()
    assert 'Edge–Cloud Monitoring Test Bench' in html
    info = json.loads(urllib.request.urlopen(server + '/api/info').read())
    assert info['window_tau'] > 0 and len(info['residual_channels']) == 4


def test_selftest_all_pass(server):
    r = post(server + '/api/selftest', {})
    assert r['passed'] == r['total'], r['checks']


def test_operation_local_rule_matches_edge():
    r = api_operation({'unavailability': 0.3, 'seed': 7})
    assert abs(r['cloud_local']['cost'] - r['edge']['cost']) < 0.05 * r['edge']['cost'] + 0.05
    assert r['cloud']['cost'] >= r['edge']['cost'] - 1e-9


def test_outage_edge_not_worse():
    r = api_outage({'n': 100})
    assert r['edge']['full'] >= r['cloud']['full']


def test_fault_overcurrent_detected():
    r = api_fault({'kind': 'overcurrent', 'seed': 3})
    assert r['hybrid'] is not None and r['hybrid'] >= 0
