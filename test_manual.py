import sys
import os
sys.path.insert(0, r"c:\AIML\Tesla_Stock_Forecasting")

try:
    from backend.main import app
    from fastapi.testclient import TestClient
    client = TestClient(app)
    print("Health:", client.get("/api/health").json())
except Exception as e:
    import traceback
    traceback.print_exc()
