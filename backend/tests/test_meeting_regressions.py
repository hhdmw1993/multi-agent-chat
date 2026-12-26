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

    async def test_incomplete_stream_never_finishes_meeting(self):
        m = await self.create()
        await consume(await api.stream_discuss(m.id))
        before = api.get_history(m.id)["history"]
        partial = 'data: {"choices":[{"delta":{"content":"Next we need"}}]}\n\n'
        for ending in (
            '',
            'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\ndata: [DONE]\n\n',
            'data: {"error":{"message":"provider error"}}\n\ndata: [DONE]\n\n',
            'data: {"choices":[{"delta":{},"finish_reason":"content_filter"}]}\n\n',
            'data: {broken}\n\ndata: [DONE]\n\n',
        ):
            with self.subTest(ending=ending):
                client = httpx.AsyncClient(transport=httpx.MockTransport(
                    lambda req: httpx.Response(200, text=partial + ending)))
                with patch.object(meeting_engine, "stream_chat", model_adapter.stream_chat), \
                     patch.object(model_adapter.httpx, "AsyncClient", return_value=client), \
                     self.assertLogs("meeting_engine"):
                    events = await consume(await api.summarize_meeting(m.id))
                self.assertIn("summary_failed", "".join(events))
                record = api.get_history(m.id)
                self.assertEqual(record["state"], "audience_qa")
                self.assertIsNone(record["summary"])
                self.assertEqual(record["history"], before)
        await consume(await api.summarize_meeting(m.id))
        self.assertEqual(api.get_history(m.id)["state"], "ended")

    async def test_completed_streams_with_terminal_marker_or_stop(self):
        for ending in ('data: [DONE]\n\n', 'data: {"choices":[{"finish_reason":"stop","delta":{}}]}\n\n'):
            stream = (': keep-alive\n\ndata:{"choices":[{"delta":{"content":"同意"}}]}\n\n'
                      'data: {"choices":[],"usage":{"total_tokens":42}}\n\n' + ending)
            client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, text=stream)))
            with patch.object(model_adapter.httpx, "AsyncClient", return_value=client):
                self.assertEqual(await model_adapter.complete_chat({}, []), "同意")

    async def test_unchanged_speech_and_short_replies(self):
        m = await self.create()
        engine = api._get_or_create_engine(m.id)
        for original in ("成本和收益要一一对应，先等等，再看看数据。", "同意", "好"):
            async def reply(*args):
                yield original
            with patch.object(meeting_engine, "stream_chat", reply):
                events = [e async for e in engine._host_warmup()]
            self.assertEqual(events[-1]["data"]["content"], original)
            self.assertEqual(api.get_history(m.id)["history"][-1]["content"], original)

    async def test_summary_gets_end_of_long_speech(self):
        m = await self.create()
        original = "Long discussion. " * 250 + "最终结论为暂缓开店。"
        m.history.append(api.Message(speaker_id="A", speaker_name="A", speaker_type="guest", content=original))
        prompts = []
        async def reply(config, messages):
            prompts.append(messages[-1]["content"])
            yield "Summary"
        with patch.object(meeting_engine, "stream_chat", reply):
            await consume(await api.summarize_meeting(m.id))
        self.assertIn(original, prompts[0])

    async def test_host_instructions_reach_only_host(self):
        m = await self.create()
        m.host.system_prompt = "主持人专属风格"
        m.tavily_key = None
        calls = []
        async def capture(config, messages, **kwargs):
            calls.append((config["apiKey"], messages))
            if len(calls) <= 2:
                yield m.agenda.model_dump_json()
            else:
                yield "Complete answer"
        with patch.object(meeting_engine, "stream_chat", capture):
            await consume(await api.stream_agenda(m.id))
            feedback = api.AgendaFeedbackRequest(meeting_id=m.id, user_feedback="调整议程")
            await consume(await api.agenda_feedback(m.id, feedback))
            await consume(await api.host_chat(m.id, feedback))
            api.cleanup_meeting(m.id)
            await consume(await api.stream_discuss(m.id))
            await consume(await api.summarize_meeting(m.id))
        self.assertGreater(len(calls), 6)
        self.assertTrue(any("guest" in key for key, _ in calls))
        for key, messages in calls:
            if key == "test-host-secret":
                self.assertEqual(messages[0], {"role": "system", "content": m.host.system_prompt})
                self.assertEqual(messages[-1]["role"], "user")
            else:
                self.assertNotIn(m.host.system_prompt, str(messages))

    async def test_agenda_chat_restored_and_quotable(self):
        m = await self.create()
        m.state = MeetingState.AGENDA_CONFIRMING
        request = api.AgendaFeedbackRequest(meeting_id=m.id, user_feedback="议程有几节？")
        events = await consume(await api.host_chat(m.id, request))
        question, answer = api.get_history(m.id)["history"]
        self.assertEqual(question["content"], request.user_feedback)
        self.assertEqual(answer["reply_to"], question["id"])
        self.assertEqual(answer["phase"], "agenda_chat")
        self.assertEqual(answer["section_idx"], -1)
        self.assertEqual(answer["content"], "A complete model reply.")
        for msg in (question, answer):
            self.assertIn(msg["id"], "".join(events))
        api.cleanup_meeting(m.id)
        engine = api._get_or_create_engine(m.id)
        self.assertNotIn(request.user_feedback, engine._build_discussion_summary())
        engine.meeting.state = MeetingState.SECTION
        await api.queue_followup(m.id, FollowUpRequest(
            id="follow", question="请解释", target="A", quote_id=answer["id"]))
        self.assertEqual(api.get_history(m.id)["history"][-1]["quote_id"], answer["id"])

    async def test_retry_replays_saved_summary_without_another_model_call(self):
        m = await self.create()
        response = await api.summarize_meeting(m.id)
        async for event in response.body_iterator:
            if "event: message_end" in event:
                break
        await response.body_iterator.aclose()
        api.cleanup_meeting(m.id)
        with patch.object(meeting_engine, "stream_chat") as model:
            retry = await consume(await api.summarize_meeting(m.id))
        model.assert_not_called()
        self.assertIn("event: report_done", "".join(retry))
        self.assertIn("A complete model reply.", "".join(retry))
        self.assertEqual(len(api.get_history(m.id)["history"]), 1)
        self.assertEqual(api.get_history(m.id)["state"], "ended")

    async def test_agenda_chat_save_failure_has_no_phantom_messages(self):
        m = await self.create()
        request = api.AgendaFeedbackRequest(meeting_id=m.id, user_feedback="请确认")
        with patch.object(api, "upsert_record", side_effect=OSError("disk full")), self.assertLogs("main_v2"):
            events = await consume(await api.host_chat(m.id, request))
        self.assertNotIn("host_chat_done", "".join(events))
        self.assertIn("event: error", "".join(events))
        self.assertEqual(m.history, [])
        self.assertEqual(api.get_history(m.id)["history"], [])

    async def test_agenda_change_saves_clean_reply_and_revised_sections(self):
        m = await self.create()
        request = api.AgendaFeedbackRequest(meeting_id=m.id, user_feedback="增加风险分析")
        replies = iter(["同意\n[NEED_REGENERATE]", '{"sections":[{"title":"风险分析"}]}'])
        async def reply(*args, **kwargs):
            yield next(replies)
        with patch.object(meeting_engine, "stream_chat", reply):
            events = await consume(await api.host_chat(m.id, request))
        self.assertIn("event: agenda", "".join(events))
        record = api.get_history(m.id)
        self.assertEqual(record["history"][-1]["content"], "同意")
        self.assertEqual(record["agenda"]["sections"][0]["title"], "风险分析")

    async def test_history_searches_past_first_page(self):
        m = await self.create()
        data = api._meeting_to_record(m)
        data["topic"] = "Old 100%_Only"
        data["guests_config"][0]["name"] = "特邀嘉宾"
        data["history"] = [{"speaker_type":"guest", "speaker_name":"A", "content":"隐藏预览"},
                           {"speaker_type":"user", "content":"pending"}]
        db.upsert_record("a-old", data)
        data.update(topic="New", history=[], guests_config=[], host_config={})
        for i in range(50):
            db.upsert_record(f"new-{i}", data)
        with closing(db.get_conn()) as conn, conn:
            conn.execute("UPDATE meeting_records SET updated_at='2026-01-01'")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as client:
            first = (await client.get("/history")).json()
            rest = (await client.get("/history", params={"offset":50, "limit":10})).json()
            self.assertEqual(len(first), 50)
            self.assertEqual(len({row["id"] for row in first + rest}), 52)
            self.assertIn("a-old", [row["id"] for row in rest])
            for query in ("100%_only", "特邀嘉宾", "隐藏预览"):
                matches = (await client.get("/history", params={"q":query})).json()
                self.assertEqual([r["id"] for r in matches], ["a-old"])
                self.assertEqual(matches[0]["msg_count"], 2)
                self.assertNotIn("history", matches[0])
                self.assertNotIn("test-host-secret", str(matches))
            for params in ({"offset":-1}, {"limit":0}, {"limit":1000}):
                self.assertEqual((await client.get("/history", params=params)).status_code, 422)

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
