import sys
import os
sys.path.insert(0, r"c:\AIML\Tesla_Stock_Forecasting")
from backend.main import get_errors

try:
    res = get_errors()
    print("Success, returned", len(res), "records")
except Exception as e:
    import traceback
    traceback.print_exc()
