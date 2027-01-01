import asyncio
import json
import tempfile
import unittest
from contextvars import copy_context
from pathlib import Path

from sekibanki import TraceRecorder, load_trace


class TraceRecorderTests(unittest.TestCase):
    def test_records_nested_spans_with_timing_and_status(self):
        with tempfile.TemporaryDirectory() as directory:
            with TraceRecorder("checkout-agent", output_dir=directory) as trace:
                with trace.span("plan", input={"question": "refund"}) as plan:
                    plan.set_output({"action": "lookup_order"})
                    with trace.span("lookup_order", kind="tool") as lookup:
                        lookup.set_output({"order_id": "A-17"})

            saved = load_trace(trace.path)

            self.assertEqual(saved.name, "checkout-agent")
            self.assertEqual(saved.status, "completed")
            self.assertEqual([event.name for event in saved.events], ["plan", "lookup_order"])
            self.assertEqual(saved.events[0].children, [saved.events[1].id])
            self.assertEqual(saved.events[1].kind, "tool")
            self.assertEqual(saved.events[1].output, {"order_id": "A-17"})
            self.assertIsNotNone(saved.events[1].duration_ms)

    def test_marks_failed_span_and_run_when_code_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "provider unavailable"):
                with TraceRecorder("broken-agent", output_dir=directory) as trace:
                    with trace.span("call-model"):
                        raise RuntimeError("provider unavailable")

            saved = load_trace(trace.path)

            self.assertEqual(saved.status, "failed")
            self.assertEqual(saved.events[0].status, "failed")
            self.assertEqual(saved.events[0].error["type"], "RuntimeError")
            self.assertEqual(saved.events[0].error["message"], "provider unavailable")

    def test_completed_traces_do_not_leave_context_variables_behind(self):
        before = set(copy_context())
        with tempfile.TemporaryDirectory() as directory:
            for _ in range(3):
                with TraceRecorder("short-run", output_dir=directory) as trace:
                    with trace.span("root"):
                        with trace.span("nested"):
                            pass
        self.assertEqual(set(copy_context()), before)

    def test_serialized_file_is_portable_json(self):
        with tempfile.TemporaryDirectory() as directory:
            with TraceRecorder("portable", output_dir=directory) as trace:
                trace.log("answer", output="42", metadata={"model": "local"})

            payload = json.loads(Path(trace.path).read_text(encoding="utf-8"))

            self.assertEqual(payload["schema_version"], 1)
            self.assertEqual(payload["events"][0]["name"], "answer")
            self.assertEqual(payload["events"][0]["metadata"]["model"], "local")


class ConcurrentTraceTests(unittest.IsolatedAsyncioTestCase):
    async def test_parallel_spans_keep_independent_parentage(self):
        with tempfile.TemporaryDirectory() as directory:
            with TraceRecorder("parallel", output_dir=directory) as trace:
                with trace.span("root"):
                    entered_a = asyncio.Event()
                    entered_b = asyncio.Event()
                    exited_a = asyncio.Event()

                    async def first():
                        with trace.span("first"):
                            entered_a.set()
                            await entered_b.wait()
                            with trace.span("first-child"):
                                pass
                        exited_a.set()

                    async def second():
                        await entered_a.wait()
                        with trace.span("second"):
                            entered_b.set()
                            await exited_a.wait()
                            with trace.span("second-child"):
                                pass

                    await asyncio.gather(first(), second())
            saved = load_trace(trace.path)
            events = {event.name: event for event in saved.events}
            self.assertEqual(events["first"].parent_id, events["root"].id)
            self.assertEqual(events["second"].parent_id, events["root"].id)
            self.assertEqual(events["first-child"].parent_id, events["first"].id)
            self.assertEqual(events["second-child"].parent_id, events["second"].id)
            self.assertCountEqual(events["root"].children, [events["first"].id, events["second"].id])
            self.assertTrue(all(event.status == "completed" for event in saved.events))


if __name__ == "__main__":
    unittest.main()
