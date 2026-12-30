"""Launch an isolated API and dashboard from the PayLens Live task."""
import os
import subprocess
import sys
import time
from urllib.request import build_opener, ProxyHandler


def main():
    if not os.environ.get("GROQ_API_KEY", "").strip():
        sys.exit("No API key supplied. Run PayLens Live again.")
    url = "http://127.0.0.1:8011"
    python = sys.executable
    api = subprocess.Popen([python, "-m", "uvicorn", "api:app", "--host", "127.0.0.1",
                            "--port", "8011", "--no-access-log", "--reload", "--reload-dir", os.getcwd()])
    del os.environ["GROQ_API_KEY"]
    http = build_opener(ProxyHandler({}))
    try:
        for _ in range(100):
            if api.poll() is not None:
                sys.exit("API did not start. Check port 8011.")
            try:
                with http.open(url + "/transactions", timeout=1):
                    break
            except OSError:
                time.sleep(.2)
        else:
            sys.exit("API startup timed out.")
        subprocess.run([python, "-m", "streamlit", "run", "ui.py", "--server.port", "8511",
                        "--server.address", "127.0.0.1", "--browser.gatherUsageStats", "false"],
                       env=dict(os.environ, PAYLENS_API=url), check=True)
    finally:
        api.terminate()
        api.wait()


if __name__ == "__main__":
    main()
