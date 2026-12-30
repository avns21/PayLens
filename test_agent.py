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
    return run("Investigate the charge", lambda s: evidence("TX-105", s), model=model, protocol="native")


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
                                next_check="Check again") for _ in range(BUDGET)])
        self.assertEqual(result["status"], "inconclusive")
        self.assertEqual(len(result["trace"]), BUDGET)

    def test_unknown_tool(self):
        self.assertEqual(simulate([call("refund")])["status"], "inconclusive")

    def test_rank_fusion(self):
        self.assertEqual(fuse(["a", "b"], ["b", "c"])[0], "b")
        self.assertEqual(search("late authorization merchant timeout")[0]["id"], "RB01")

    def test_plain_answer_requires_cited_finish(self):
        result = simulate([AIMessage(content="Unsupported answer"),
                           call("inspect_events", source="gateway"),
                           call("finish", diagnosis="One capture observed.", evidence=["E1"],
                                next_check="Review webhook history.")])
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["trace"][0]["tool"], "none")

    def test_sanitized_provider_errors(self):
        import groq
        import httpx
        for code, cls, expected, label in [
                (400, groq.BadRequestError, 502, "generated tool call"),
                (429, groq.RateLimitError, 429, "rate limit")]:
            response = httpx.Response(code, request=httpx.Request("POST", "https://example.invalid"))
            error = cls("tool_use_failed PRIVATE_DATA", response=response, body=None)
            with patch.dict("os.environ", GROQ_API_KEY="placeholder"), patch("api.run", side_effect=error):
                result = TestClient(app).post("/transactions/TX-105/investigate", json={"question": "Why?"})
                self.assertEqual(result.status_code, expected)
                self.assertIn(label, result.text)
                self.assertNotIn("PRIVATE_DATA", result.text)

    def test_json_actions_validate_and_recover(self):
        model = Mock()
        model.invoke.side_effect = [AIMessage(content=text) for text in [
            '{"tool":"refund","args":{}}',
            '{"tool":"inspect_events","args":{"source":"gateway"}}',
            '{"tool":"finish","args":{"diagnosis":"One capture","evidence":["E1"],"next_check":"none"}}',
            '{"tool":"finish","args":{"diagnosis":"One capture","evidence":["E1"],"next_check":"Verify settlement."}}'
        ]]
        read = Mock(return_value=evidence("TX-105", "gateway"))
        result = run("Double charge?", read, model=model)
        read.assert_called_once_with("gateway")
        self.assertEqual(result["next_check"], "Verify settlement.")
        self.assertEqual(result["status"], "review")
