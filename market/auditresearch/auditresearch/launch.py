"""Launch the local server by absolute path when the host expands the plugin root."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from auditresearch.mcp_server import serve

if __name__ == "__main__":
    serve()
