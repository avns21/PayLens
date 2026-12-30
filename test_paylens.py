import unittest
from paylens import Event, investigate, report


class TriageTests(unittest.TestCase):
    def test_fixtures(self):
        for n, code in enumerate(["late_authorization", "multiple_captures", "capture_failure",
                                  "delivery_gap", "repeated_webhook"], 101):
            with self.subTest(n=n):
                result = report(f"TX-{n}")
                self.assertEqual([f["code"] for f in result["findings"]], [code])
                ids = {e["id"] for e in result["timeline"]}
                self.assertTrue(set(result["findings"][0]["evidence"]) <= ids)

    def test_replayed_capture_record(self):
        capture = Event(4, "gateway", "captured", "c1")
        self.assertEqual(investigate([capture, capture])["status"], "inconclusive")

    def test_timeout_alone_is_ambiguous(self):
        self.assertEqual(investigate([Event(1, "merchant", "timeout", "r")])["findings"], [])

    def test_out_of_order_input(self):
        events = [Event(8, "merchant", "timeout", "r"), Event(2, "gateway", "authorized", "a")]
        self.assertFalse(investigate(events)["findings"])
