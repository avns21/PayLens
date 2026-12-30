import unittest
from unittest.mock import Mock, patch
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from api import app
from agent import run, BUDGET
from evidence import evidence
from retrieval import fuse, search


def call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "test"}])


def simulate(calls):
    model = Mock()
    model.bind_tools.return_value.invoke.side_effect = calls
    return run("Investigate the charge", lambda s: evidence("TX-105", s), model=model)


class Integration(unittest.TestCase):
    def test_routes(self):
        client = TestClient(app)
        ids = client.get("/transactions").json()
        self.assertEqual(len(ids), 55)
        for tx in ids:
            self.assertTrue(client.get(f"/transactions/{tx}/baseline").json()["timeline"])
        self.assertEqual(client.get("/transactions/TX-105/events/webhook").json()[0]["id"], "E2")
        self.assertEqual(client.get("/transactions/bad/events/order").status_code, 404)
        with patch.dict("os.environ", GROQ_API_KEY=""):
            self.assertEqual(client.post("/transactions/TX-105/investigate",
                                         json={"question": "Why?"}).status_code, 503)

    def test_tool_loop(self):
        result = simulate([call("inspect_events", source="gateway"),
                           call("inspect_events", source="webhook"),
                           call("search_runbooks", query="Repeated webhook notification"),
                           call("finish", diagnosis="One observed capture and two deliveries.",
                                evidence=["E1", "E2", "E3", "RB05"], next_check="Check deduplication.")])
        self.assertEqual(result["status"], "review")
        self.assertEqual(len(result["trace"]), 3)

    def test_reject_unknown_citations(self):
        result = simulate([call("finish", diagnosis="Unverified", evidence=["E88"],
                                next_check="Check") for _ in range(BUDGET)])
        self.assertEqual(result["status"], "inconclusive")
        self.assertEqual(len(result["trace"]), BUDGET)

    def test_unknown_tool(self):
        self.assertEqual(simulate([call("refund")])["status"], "inconclusive")

    def test_rank_fusion(self):
        self.assertEqual(fuse(["a", "b"], ["b", "c"])[0], "b")
        self.assertEqual(search("late authorization merchant timeout")[0]["id"], "RB01")
