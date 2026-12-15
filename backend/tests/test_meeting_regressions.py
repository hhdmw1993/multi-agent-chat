"""Run from backend with python -m unittest discover -s tests."""
import asyncio
import json
import io
import os
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import httpx

# db.py initializes its schema on import; isolate that initial connection too.
with tempfile.TemporaryDirectory() as scratch, patch.dict(
    os.environ, MULTI_CHAT_DB_PATH=str(Path(scratch) / "bootstrap.db")
):
    import main_v2 as api
    from core import db, meeting_engine, model_adapter
    from models.schemas import Agenda, AgendaSection, CreateMeetingRequest, FollowUpRequest, MeetingState


async def fake_chat(*args, **kwargs):
    yield "A complete model reply."


async def consume(response):
    return [event async for event in response.body_iterator]


class MeetingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "meetings.db"
        for mock in (
            patch.object(db, "DB_PATH", str(self.path)),
            patch.dict(os.environ, MULTI_CHAT_KEY_FILE=str(self.path) + ".key"),
            patch.object(meeting_engine, "stream_chat", fake_chat),
            patch.object(meeting_engine, "VectorMemory", autospec=True),
        ):
            obj = mock.start()
            self.addCleanup(mock.stop)
            if hasattr(obj, "return_value"):
                obj.return_value.is_ready = False
        db.init_db()

    async def create(self):
        req = CreateMeetingRequest(
            topic="Pricing", tavily_key="test-search-secret",
            embedding_config={"model": "embed", "apiKey": "test-embed-secret"},
            host={"name": "Host", "model_config": {"apiKey": "test-host-secret"}},
            guests=[{"id": g, "name": g, "model_config": {"apiKey": "test-guest-" + g}}
                    for g in ("A", "B", "C")])
        mid = (await api.create_meeting(req))["meeting_id"]
        self.addCleanup(api.cleanup_meeting, mid)
        m = api.meetings[mid]
        m.agenda = Agenda(topic=m.topic, total_duration=10, sections=[
            AgendaSection(title="Pricing", description="Cost", duration_minutes=10, order=1)])
        # Exercise model streaming without embedding or search services.
        m.embedding_config = None
        return m

    async def test_roundtable_roles_survive_archive_and_resume(self):
        request = CreateMeetingRequest(
            topic="Panel", host={"name": "Chair", "face": 0, "model_config": {"apiKey": "fake"}},
            guests=[{"id": "guest", "name": "Casey", "role": "Researcher", "face": 6},
                    {"id": "legacy", "name": "Old client"}])
        mid = (await api.create_meeting(request))["meeting_id"]
        self.addCleanup(api.cleanup_meeting, mid)
        participants = api.list_history()[0]["participants"]
        self.assertEqual([p["face"] for p in participants], [0, 6, None])
        self.assertEqual(participants[1]["role"], "Researcher")
        restored = api._rebuild_meeting_from_record(api.get_history(mid), mid)
        self.assertEqual(restored.host.face, 0)
        self.assertEqual(restored.guests[0].role, "Researcher")
        self.assertEqual(restored.guests[0].face, 6)
        self.assertEqual(restored.guests[1].role, "")

    async def test_private_credentials_and_restart(self):
        m = await self.create()
        public = json.dumps(api.get_history(m.id))
        for value in ("test-search-secret", "test-host-secret", "test-guest-A", "test-embed-secret"):
            self.assertNotIn(value, public)
        api.cleanup_meeting(m.id)
        self.assertTrue(api._restore_meeting_from_db(m.id))
        self.assertEqual(api.meetings[m.id].embedding_config["apiKey"], "test-embed-secret")
        self.assertEqual(api.model_configs_store[m.id]["B"]["apiKey"], "test-guest-B")
        self.assertEqual(api.meetings[m.id].tavily_key, "test-search-secret")
        self.assertEqual((Path(str(self.path) + ".key").stat().st_mode & 0o777), 0o600)

    async def test_legacy_migration_is_idempotent(self):
        m = await self.create()
        with closing(db.get_conn()) as conn, conn:
            conn.execute("DELETE FROM meeting_credentials")
            conn.execute("PRAGMA user_version=0")
            conn.execute("UPDATE meeting_records SET host_config=?, tavily_key=?, state='ended', history=?",
                         (json.dumps({"model_config": {"apiKey": "old-secret"}}), "old-search",
                          json.dumps([{"speaker_type": "host", "content": "Final summary"}])))
        db.init_db()
        db.init_db()
        record = api.get_history(m.id)
        self.assertNotIn("old-secret", json.dumps(record))
        self.assertEqual(record["summary"], "Final summary")
        self.assertEqual(db.get_record(m.id, with_credentials=True)["host_config"]["model_config"]["apiKey"], "old-secret")
        db.delete_record(m.id)
        with closing(db.get_conn()) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM meeting_credentials").fetchone()[0], 0)

    async def test_named_guest_moves_to_front(self):
        m = await self.create()
        engine = api._get_or_create_engine(m.id)
        engine.apply_intervention("call_on_guest", "C")
        await consume(await api.stream_discuss(m.id))
        self.assertEqual([h.speaker_id for h in m.history if h.section_idx == 0 and h.speaker_type == "guest"],
                         ["C", "A", "B"])

    async def test_partial_section_then_partial_free_talk(self):
        m = await self.create()
        response = await api.stream_discuss(m.id)
        async for _ in response.body_iterator:
            if m.history and m.history[-1].speaker_id == "A":
                break
        await response.body_iterator.aclose()
        before = api.get_history(m.id)["history"]
        response = await api.resume_meeting(m.id)
        async for event in response.body_iterator:
            self.assertNotIn("event: error", event)
            h = api.meetings[m.id].history[-1]
            if h.phase == "free_talk" and h.speaker_id == "A":
                break
        await response.body_iterator.aclose()
        await consume(await api.resume_meeting(m.id))
        record = api.get_history(m.id)
        self.assertEqual(record["state"], "audience_qa")
        history = record["history"]
        self.assertEqual(before, history[:len(before)])
        self.assertEqual([h["speaker_id"] for h in history if h["phase"] == "free_talk"], ["A", "B", "C"])
        self.assertEqual([h["speaker_id"] for h in history if h["phase"] == "section" and h["speaker_type"] == "guest"],
                         ["A", "B", "C"])
        self.assertEqual(sum(h["phase"] == "wrapup" for h in history), 1)

    async def test_resume_after_final_guest_before_wrapup(self):
        m = await self.create()
        m.agenda.sections.append(AgendaSection(title="Review", description="Tradeoffs", duration_minutes=5, order=2))
        response = await api.stream_discuss(m.id)
        async for _ in response.body_iterator:
            if m.history and m.history[-1].speaker_id == "C":
                break
        await response.body_iterator.aclose()
        await consume(await api.resume_meeting(m.id))
        history = api.get_history(m.id)["history"]
        self.assertEqual([h["section_idx"] for h in history if h["phase"] == "wrapup"], [0, 1])
        for i in (0, 1):
            self.assertEqual([h["speaker_id"] for h in history if h["section_idx"] == i
                              and h["speaker_type"] == "guest"], ["A", "B", "C"])

    async def test_public_history_http_after_restart(self):
        m = await self.create()
        api.cleanup_meeting(m.id)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app),
                                     base_url="http://test") as client:
            r = await client.get(f"/history/{m.id}")
            self.assertEqual(r.status_code, 200)
            self.assertNotIn("test-host-secret", r.text)
            self.assertNotIn("test-embed-secret", r.text)
            self.assertNotIn("test-search-secret", r.text)
            self.assertNotIn("test-guest-", r.text)
            self.assertNotIn("apiKey", r.text)

    async def test_summary_survives_restart(self):
        m = await self.create()
        await consume(await api.summarize_meeting(m.id))
        api.cleanup_meeting(m.id)
        record = api.get_history(m.id)
        self.assertEqual(record["state"], "ended")
        self.assertEqual(record["summary"], "A complete model reply.")
        self.assertTrue(api.list_history()[0]["has_summary"])
        await consume(await api.resume_meeting(m.id))
        self.assertEqual(api.get_history(m.id), record)


    async def test_live_question_targets_a_previous_guest_without_consuming_a_turn(self):
        m = await self.create()
        response = await api.stream_discuss(m.id)
        async for event in response.body_iterator:
            if m.history and m.history[-1].speaker_id == "A":
                break
        quote = m.history[-1]
        self.assertIn(quote.id, event)
        engine = api.engines[m.id]
        engine.apply_intervention("pause")
        request = FollowUpRequest(id="question", target="A", question="Which trial?", quote_id=quote.id)
        self.assertEqual((await api.queue_followup(m.id, request))["status"], "queued")
        await api.queue_followup(m.id, request)
        with self.assertRaises(api.HTTPException) as conflict:
            await api.resume_meeting(m.id)
        self.assertEqual(conflict.exception.status_code, 409)
        self.assertIs(api.engines[m.id], engine)
        with self.assertRaises(api.HTTPException):
            await api.summarize_meeting(m.id)
        engine.apply_intervention("resume")
        prompts = []

        async def capture(config, messages, **kwargs):
            prompts.append(messages[-1]["content"])
            yield "Specific answer."

        with patch.object(meeting_engine, "stream_chat", capture):
            events = await consume(response)
        self.assertIn("Which trial?", prompts[0])
        self.assertIn(quote.content, prompts[0])
        self.assertEqual([h.speaker_id for h in m.history if h.phase == "section"
                          and h.speaker_type == "guest"], ["A", "B", "C"])
        replies = [h for h in m.history if h.reply_to == request.id]
        self.assertEqual([h.speaker_id for h in replies], ["A"])
        self.assertEqual((await api.queue_followup(m.id, request))["status"], "answered")
        self.assertIn(replies[0].id, "".join(events))
        saved = api.get_history(m.id)["history"]
        self.assertEqual([h["quote_id"] for h in saved if h["id"] == request.id], [quote.id])

    async def test_disconnect_mid_answer_keeps_only_one_durable_reply(self):
        m = await self.create()
        response = await api.stream_discuss(m.id)
        async for event in response.body_iterator:
            if m.state == MeetingState.FREE_TALK:
                break
        req = FollowUpRequest(id="q1", target="B", question="Any evidence?", quote_id=m.history[0].id)
        await api.queue_followup(m.id, req)
        await api.queue_followup(m.id, FollowUpRequest(id="q2", target="A", question="Next?"))
        async for event in response.body_iterator:
            if '"reply_to": "q1"' in event:
                break
        self.assertIn('"reply_to": "q1"', event)
        await response.body_iterator.aclose()
        api.cleanup_meeting(m.id)
        await consume(await api.resume_meeting(m.id))
        record = api.get_history(m.id)
        self.assertEqual([h["reply_to"] for h in record["history"] if h.get("reply_to")], ["q1", "q2"])
        self.assertEqual([h["speaker_id"] for h in record["history"] if h["phase"] == "free_talk"],
                         ["A", "B", "C"])
        self.assertEqual(record["state"], "audience_qa")

    async def test_followup_input_and_storage_failures(self):
        m = await self.create()
        m.state = MeetingState.SECTION
        req = FollowUpRequest(id="q", target="C", question="Why?")
        for change in ({"target": "unknown"}, {"quote_id": "missing"}, {"question": "  "}):
            with self.assertRaises(api.HTTPException):
                await api.queue_followup(m.id, req.model_copy(update=change))
        with patch.object(api, "upsert_record", side_effect=OSError("write failed")):
            with self.assertRaises(OSError):
                await api.queue_followup(m.id, req)
        self.assertEqual(m.history, [])
        await api.queue_followup(m.id, req)
        with self.assertRaises(api.HTTPException):
            await api.queue_followup(m.id, req.model_copy(update={"question": "Different?"}))

    async def test_retry_failed_followup(self):
        m = await self.create()
        m.state = MeetingState.SECTION
        req = FollowUpRequest(id="retry", target="B", question="Why?")
        await api.queue_followup(m.id, req)
        engine = api.engines[m.id]

        async def empty(*args):
            yield " "

        with patch.object(meeting_engine, "stream_chat", empty):
            _ = [ev async for ev in engine.answer_followups()]
        self.assertEqual(m.history[-1].status, "failed")
        await api.queue_followup(m.id, req)
        _ = [ev async for ev in engine.answer_followups()]
        self.assertEqual(len(m.history), 2)
        self.assertEqual(m.history[0].status, "answered")
        self.assertEqual(m.history[1].reply_to, "retry")

    async def test_summary_timeout_does_not_save_partial_text(self):
        m = await self.create()
        await consume(await api.stream_discuss(m.id))
        before = api.get_history(m.id)["history"]

        async def interrupted(*args):
            yield "partial answer"
            raise TimeoutError("interrupted")

        with patch.object(meeting_engine, "stream_chat", interrupted), self.assertLogs("meeting_engine"):
            events = await consume(await api.summarize_meeting(m.id))
        self.assertIn("summary_failed", "".join(events))
        record = api.get_history(m.id)
        self.assertIsNone(record["summary"])
        self.assertEqual(record["history"], before)
        self.assertEqual(record["state"], "audience_qa")
        api.cleanup_meeting(m.id)
        await consume(await api.summarize_meeting(m.id))
        self.assertEqual(api.get_history(m.id)["summary"], "A complete model reply.")

    async def test_legacy_message_id_stable_after_restore(self):
        m = await self.create()
        record = db.get_record(m.id, with_credentials=True)
        record["history"] = [{"speaker_name": "A", "speaker_type": "guest", "content": "Old speech"}]
        db.upsert_record(m.id, record)
        first = api.get_history(m.id)["history"][0]["id"]
        api.cleanup_meeting(m.id)
        restored = api._get_or_create_engine(m.id).meeting
        self.assertEqual(restored.history[0].id, first)
        await api.save_meeting_now(m.id)
        self.assertEqual(api.get_history(m.id)["history"][0]["id"], first)

    async def test_material_preview_and_history_round_trip(self):
        import pymupdf
        from docx import Document

        word = Document()
        word.add_paragraph("Word content")
        data = io.BytesIO()
        word.save(data)
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((40, 40), "PDF content")
            pdf_data = pdf.tobytes()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as client:
            for filename, content in [("broken.pdf", b"invalid"), ("empty.txt", b" "), ("bad.md", b"\xff")]:
                r = await client.post("/materials/preview", files={"file": (filename, content)})
                self.assertEqual(r.status_code, 400)
            self.assertEqual(api.list_history(), [])
            files = []
            for name, body in [("pdf.pdf", pdf_data), ("doc.docx", data.getvalue()), ("long.txt", b"x" * 8100)]:
                r = await client.post("/materials/preview", files={"file": (name, body)})
                self.assertEqual(r.status_code, 200)
                files.append(r.json())
            self.assertEqual(files[0]["content"], "PDF content")
            self.assertEqual(files[1]["content"], "Word content")
            self.assertEqual(files[2]["chars"], 8100)
            self.assertEqual(len(files[2]["content"]), 8000)
            files.append({"name": "legacy", "content": "previous"})
            r = await client.post("/meetings", json={
                "topic": "Test", "host": {"model_config": {"platform": "ollama", "model": "demo"}},
                "guests": [{"name": "Guest"}], "materials": files})
            mid = r.json()["meeting_id"]
            self.addCleanup(api.cleanup_meeting, mid)
            api.cleanup_meeting(mid)
            restored = api._get_or_create_engine(mid).meeting
            self.assertEqual(restored.materials[-1]["filename"], "legacy")
            self.assertEqual(restored.materials[2]["chars"], 8100)
            self.assertEqual(len(restored.materials[2]["text"]), 8000)

    async def test_model_preflight_uses_stream_without_blank_auth(self):
        seen = []

        async def handler(request):
            seen.append(request)
            return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"ok"}}]}\n\n')

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        config = {"platform": "ollama", "model": "demo", "apiKey": ""}
        with patch.object(model_adapter.httpx, "AsyncClient", return_value=client):
            self.assertTrue((await api.test_model_connection(config))["ok"])
        self.assertEqual(str(seen[0].url), "http://localhost:11434/v1/chat/completions")
        self.assertTrue(json.loads(seen[0].content)["stream"])
        self.assertNotIn("authorization", seen[0].headers)
        for invalid in ({}, {"platform": "openai", "model": "demo"}, {**config, "baseUrl": "invalid"}):
            self.assertFalse((await api.test_model_connection(invalid))["ok"])
            with self.assertRaises(api.HTTPException):
                await api.create_meeting(CreateMeetingRequest(topic="Test", host={"model_config": invalid}, guests=[]))
        self.assertEqual(api.list_history(), [])


class TimeoutTests(unittest.IsolatedAsyncioTestCase):
    async def test_actual_waits_are_bounded(self):
        for scenario, reason in (("headers", "首token"), ("silent", "首token"), ("heartbeat", "首token"),
                                 ("after_token", "间token"), ("total", "总时限")):
            with self.subTest(scenario=scenario):
                class Body(httpx.AsyncByteStream):
                    async def __aiter__(self):
                        if scenario == "after_token":
                            yield b'data: {"choices":[{"delta":{"content":"begin"}}]}\n\n'
                        while scenario in ("heartbeat", "total"):
                            await asyncio.sleep(0.002)
                            yield b': heartbeat\n\n'
                        await asyncio.Event().wait()

                async def handler(request):
                    if scenario == "headers":
                        await asyncio.Event().wait()
                    return httpx.Response(200, stream=Body())

                client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
                with patch.object(model_adapter.httpx, "AsyncClient", return_value=client), \
                     patch.object(model_adapter, "FIRST_TOKEN_TIMEOUT", 0.08), \
                     patch.object(model_adapter, "INTER_TOKEN_TIMEOUT", 0.08), \
                     patch.object(model_adapter, "TOTAL_TIMEOUT", 0.02 if scenario == "total" else 1):
                    async def run():
                        return [token async for token in model_adapter.stream_chat({}, [])]
                    with self.assertRaisesRegex(TimeoutError, reason):
                        await asyncio.wait_for(run(), 2)
                self.assertTrue(client.is_closed)
