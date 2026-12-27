"""A stand-in for the language model, so that the whole stack can be tested without a GPU.

It speaks the OpenAI chat API and knows the answers to a few fixed questions. It answers one only if
a passage in the prompt really contains the quote, so upload and search still have to work. Every
other question has no answer.

Runs in a plain Python container (compose.e2e.yaml), so it uses only the standard library.
"""

import json
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

# Question: (exact quote, answer)
ANSWERS = {
    "How long is the warranty of the X200 pump?": (
        "24 month warranty",
        "The warranty is 24 months.",
    ),
    "How heavy is the X200 pump?": ("weighs 14 kg", "It weighs 14 kg."),
    "How heavy is the X200 pump, and which color does it have?": (
        "weighs 14 kg without packaging and is painted blue",
        "It weighs 14 kg and is blue.",
    ),
    "Does the X200 pump need oil?": ("needs no oil", "No, it needs no oil."),
    "Tell me everything about the X200 pump.": ("weighs 14 kg", "It weighs 14 kg. " * 100),
}
REWRITES = {"And how heavy is it?": "How heavy is the X200 pump?"}
# Every second attempt fails, beginning with the first, so that a test can try again.
UNRELIABLE = {"Does the X200 pump need oil?"}
# This answer takes so long that a test can stop it.
SLOW = {"Tell me everything about the X200 pump."}

_PIECE_CHARS = 12


def reply_to(purpose: str, data: Any, question: str) -> dict[str, Any]:
    """`purpose` is the name of the schema that the reply must have."""
    match purpose:
        case "StandaloneQuestion":
            return {"question": REWRITES.get(question, question)}
        case "SearchPlan":
            return {"missing": [], "queries": []}
        case "Evidence":
            quote, text = ANSWERS.get(question, ("", ""))
            found = [p["number"] for p in data if quote and quote in p["text"]]
            citations = [{"passage": number, "quote": quote} for number in found[:1]]
            return {
                "answerable": bool(found),
                "citations": citations,
                "text": text if found else "",
            }
    raise ValueError(f"Unknown purpose: {purpose}")


class Model(BaseHTTPRequestHandler):
    _lock = threading.Lock()
    _attempts = 0  # Shared by all requests, because each one is a new object.

    def do_GET(self) -> None:
        self._send(200, {"data": []})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        purpose = body["response_format"]["json_schema"]["name"]
        # The prompt is "<label>:\n<JSON>\n\nQuestion:\n<question>", see `prompts.py`.
        prompt, _, question = body["messages"][-1]["content"].rpartition("\n\nQuestion:\n")
        data = json.loads(prompt.partition("\n")[2])
        if question in UNRELIABLE and purpose == "SearchPlan" and self._fails_now():
            self._send(503, {"error": "Simulated outage"})
            return
        content = json.dumps(reply_to(purpose, data, question))
        usage = {"prompt_tokens": len(prompt) // 4, "completion_tokens": len(content) // 4}
        if body.get("stream"):
            self._stream(content, usage, pause=0.2 if question in SLOW else 0.01)
        else:
            choice = {"message": {"content": content}, "finish_reason": "stop"}
            self._send(200, {"choices": [choice], "usage": usage})

    def _fails_now(self) -> bool:
        with self._lock:
            Model._attempts += 1
            return Model._attempts % 2 == 1

    def _stream(self, content: str, usage: dict[str, int], pause: float) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            for event in _events(content, usage):
                self.wfile.write(f"data: {event}\n\n".encode())
                self.wfile.flush()
                time.sleep(pause)
        except OSError:
            self.log_message("stopped by the client")

    def _send(self, status: int, body: dict[str, Any]) -> None:
        content = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)


def _events(content: str, usage: dict[str, int]) -> Iterator[str]:
    for start in range(0, len(content), _PIECE_CHARS):
        delta = {"content": content[start : start + _PIECE_CHARS]}
        yield json.dumps({"choices": [{"delta": delta, "finish_reason": None}]})
    yield json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]})
    yield json.dumps({"choices": [], "usage": usage})
    yield "[DONE]"


if __name__ == "__main__":
    ThreadingHTTPServer(("", 8080), Model).serve_forever()
