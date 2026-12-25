import os

# ONNX Runtime reports usage to Microsoft by default. It reads this once, when it is first
# imported, and this file always runs before the module that imports it.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"
