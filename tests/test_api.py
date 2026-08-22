import sys
import os
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.main import app

client = TestClient(app)

def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200

def test_predict_requires_horizon_1():
    with TestClient(app) as client:
        response = client.post("/api/predict", json={"horizon": "7_days"})
        assert response.status_code == 400
        assert "horizon=1" in response.text
    
def test_walk_forward():
    with TestClient(app) as client:
        response = client.get("/api/walk-forward")
        assert response.status_code == 200
        assert isinstance(response.json(), list)
