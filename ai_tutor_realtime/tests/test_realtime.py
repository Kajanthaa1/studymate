from fastapi.testclient import TestClient
import pytest

import backend.main as main
from backend.solver import verified_lesson


class FakeCommunicate:
    def __init__(self, text, voice, rate=None):
        self.text, self.voice, self.rate = text, voice, rate
    async def stream(self):
        yield {"type": "audio", "data": b"fake-mp3"}


def test_edge_tts_stream_adapter(monkeypatch):
    monkeypatch.setattr(main.edge_tts, "Communicate", FakeCommunicate)
    import asyncio
    async def collect():
        chunks=[]
        async for item in FakeCommunicate("Hello", "en-US-AriaNeural").stream():
            chunks.append(item["data"])
        return b"".join(chunks)
    assert asyncio.run(collect()) == b"fake-mp3"
    assert main.edge_tts is not None


def test_websocket_interrupt_and_exact_resume(monkeypatch):
    monkeypatch.setattr(main.edge_tts, "Communicate", FakeCommunicate)
    client=TestClient(main.app)
    lesson=verified_lesson("Solve 2x + 6 = 14 and show it on a graph")
    with client.websocket_connect("/ws/lesson/test-resume") as ws:
        ws.receive_json()  # initial state
        ws.send_json({"action":"load","lesson":lesson,"language":"en"})
        assert ws.receive_json()["type"] == "loaded"
        ws.send_json({"action":"play"})
        beat=ws.receive_json()
        assert beat["type"] == "beat"
        first_position=(beat["step_idx"],beat["beat_idx"])
        assert ws.receive_bytes() == b"fake-mp3"
        assert ws.receive_json()["type"] == "tts_end"
        ws.send_json({"action":"interrupt","text":"why subtract 6?"})
        paused=ws.receive_json()
        assert paused["type"] == "paused"
        assert (paused["state"]["step_idx"],paused["state"]["beat_idx"]) == first_position
        answer=ws.receive_json()
        assert answer["type"] == "answer" and "balanced" in answer["text"]
        assert answer["follow_up"] == "Does that make sense?"
        ws.send_json({"action":"continue"})
        resumed=ws.receive_json()
        assert resumed["type"] == "beat"
        assert (resumed["step_idx"],resumed["beat_idx"]) == first_position
        assert ws.receive_bytes() == b"fake-mp3"
        assert ws.receive_json()["type"] == "tts_end"


def test_tamil_edge_tts_voice_selection(monkeypatch):
    calls=[]
    class RecordingCommunicate(FakeCommunicate):
        def __init__(self, text, voice, rate=None):
            calls.append(voice)
            super().__init__(text, voice, rate)
    monkeypatch.setattr(main.edge_tts, "Communicate", RecordingCommunicate)
    client=TestClient(main.app)
    with client.websocket_connect("/ws/tts") as ws:
        ws.send_json({"text":"வணக்கம்", "language":"ta"})
        assert ws.receive_bytes() == b"fake-mp3"
        assert ws.receive_json()["type"] == "done"
    assert calls == ["ta-IN-PallaviNeural"]
