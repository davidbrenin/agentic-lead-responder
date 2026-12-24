"""Serve the demo and run live messages through the agent.

    python demo/serve.py --port 8000

Static files come from demo/. POST /api/run accepts {"message": "..."} and
returns both the agent and baseline results in the same shape as demo.json.
The Groq key is read from the server environment and never reaches the browser.
"""

import argparse
import json
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from eval.runner import run_agent  # noqa: E402
from lead_agent import config  # noqa: E402
from lead_agent.baseline import run_baseline  # noqa: E402

MAX_MESSAGE = 1000
MOCK = False


def cost_usd(tokens_in: int, tokens_out: int) -> float:
    return (tokens_in / 1_000_000) * config.PRICE_INPUT_PER_M + (
        tokens_out / 1_000_000
    ) * config.PRICE_OUTPUT_PER_M


def pack(result: dict) -> dict:
    return {
        "action": result["action"],
        "category": result["category"],
        "draft": result["draft"],
        "steps": result["steps"],
        "tool_calls": result["tool_calls"],
        "latency_ms": round(result["latency_ms"], 1),
        "cost_usd": round(
            cost_usd(result["tokens_in"], result["tokens_out"]), 8
        ),
        "correct": None,
        "trace": result["trace"],
    }


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DEMO), **kwargs)

    def do_GET(self):  # noqa: N802
        if self.path == "/api/run":
            self._json(200, {"live": True, "mock": MOCK})
            return
        super().do_GET()

    def do_POST(self):  # noqa: N802
        if self.path != "/api/run":
            self._json(404, {"error": "not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError):
            self._json(400, {"error": "invalid json"})
            return

        message = str(payload.get("message", "")).strip()
        if not message:
            self._json(400, {"error": "message is required"})
            return
        if len(message) > MAX_MESSAGE:
            self._json(400, {"error": f"message too long (max {MAX_MESSAGE})"})
            return
        if not config.has_api_key():
            self._json(
                400,
                {"error": "GROQ_API_KEY is not set on the server"},
            )
            return

        try:
            agent_raw = run_agent(message, mock=MOCK)
            baseline_raw = run_baseline(message, mock=MOCK)
        except Exception as err:  # surface the reason to the UI
            self._json(500, {"error": str(err)[:300]})
            return

        for raw in (agent_raw, baseline_raw):
            if raw["action"] == "error":
                reason = next(
                    (t.get("error") for t in raw["trace"] if t.get("type") == "error"),
                    "model call failed",
                )
                self._json(502, {"error": reason})
                return

        agent = pack(agent_raw)
        baseline = pack(baseline_raw)

        self._json(
            200,
            {
                "message": message,
                "mock": MOCK,
                "agent": agent,
                "baseline": baseline,
            },
        )

    def _json(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        if fmt.startswith("POST"):
            sys.stderr.write("POST %s -> %s\n" % (self.path, args[1] if len(args) > 1 else ""))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--mock", action="store_true", help="use the offline mock model")
    args = parser.parse_args()

    global MOCK
    MOCK = args.mock

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(
        f"Demo on http://{args.host}:{args.port} (live mode uses {config.MODEL})\n"
        "Keep this on localhost: the server signs requests with your key."
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
