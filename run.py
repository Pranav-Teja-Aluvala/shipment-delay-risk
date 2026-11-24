import subprocess
import sys
import time

import httpx

from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    with subprocess.Popen([sys.executable, "-m", "uvicorn", "api:app"], cwd=ROOT) as server:
        try:
            for _ in range(50):
                try:
                    if httpx.get("http://127.0.0.1:8000/health", timeout=1).is_success:
                        break
                except httpx.RequestError:
                    pass
                time.sleep(.2)
            else:
                raise RuntimeError("The API did not become ready.")
            subprocess.run([sys.executable, "-m", "streamlit", "run", "dashboard.py",
                            "--server.headless=true", "--server.address=0.0.0.0"], cwd=ROOT, check=True)
        finally:
            server.terminate()


if __name__ == "__main__":
    main()
