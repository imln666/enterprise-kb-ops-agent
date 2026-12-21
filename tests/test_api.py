from starlette.testclient import TestClient

from enterprise_kb_ops_agent import api as api_module
from enterprise_kb_ops_agent.config import Settings


class DummySettings(Settings):
    embed_api_key: str = "dummy"

def test_health():
    client = TestClient(api_module.app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"