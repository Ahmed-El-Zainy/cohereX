from __future__ import annotations

import io
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from coherex_minutes.asr_server import create_app, main

MODEL = "CohereLabs/cohere-transcribe-2.0"
AUTH = {"Authorization": "Bearer asr-secret"}


def wav(seconds=1.0, rate=16_000, channels=1):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"\x01\x00" * int(seconds * rate) * channels)
    return buffer.getvalue()


def make_client(transcribe=lambda pcm, language, mode: "نص"):
    return TestClient(create_app(transcribe, MODEL, "asr-secret"))


def post(client, audio=None, headers=AUTH, **data):
    return client.post(
        "/v1/audio/transcriptions",
        headers=headers,
        files={"file": ("000000.wav", wav() if audio is None else audio, "audio/wav")},
        data={"model": MODEL, "language": "ar", **data},
    )


def test_transcribes_what_the_worker_sends():
    calls = []

    def transcribe(pcm, language, mode):
        calls.append((len(pcm), language, mode))
        return "لجنة الاستثمار MIC"

    response = post(make_client(transcribe), wav(30.02))
    assert response.status_code == 200
    assert response.json() == {"text": "لجنة الاستثمار MIC"}
    assert calls == [(int(30.02 * 16_000) * 2, "ar", "verbatim")]


def test_transcript_mode_is_passed_on():
    client = make_client(lambda pcm, language, mode: mode)
    assert post(client, transcript_mode="clean").json()["text"] == "clean"
    assert post(client, transcript_mode="other").status_code == 400


def test_key_protects_v1_but_not_health():
    client = make_client()
    assert client.get("/health").status_code == 200
    assert client.get("/v1/models").status_code == 401
    assert post(client, headers={"Authorization": "Bearer wrong"}).status_code == 401
    models = client.get("/v1/models", headers=AUTH).json()
    assert [entry["id"] for entry in models["data"]] == [MODEL]


def test_rejects_a_worker_configured_for_another_model():
    response = post(make_client(), model="CohereLabs/cohere-transcribe-arabic-07-2026")
    assert response.status_code == 404


@pytest.mark.parametrize(
    "audio", [b"not a wav", wav(0), wav(rate=8_000), wav(channels=2), wav(36)],
    ids=["garbage", "empty", "8khz", "stereo", "too-long"],
)
def test_rejects_audio_the_model_cannot_take(audio):
    assert post(make_client(), audio).status_code == 400


def test_requests_run_one_at_a_time():
    guard, running, peak = threading.Lock(), 0, 0

    def transcribe(pcm, language, mode):
        nonlocal running, peak
        with guard:
            running += 1
            peak = max(peak, running)
        time.sleep(0.05)
        with guard:
            running -= 1
        return "ok"

    client = make_client(transcribe)
    with ThreadPoolExecutor(3) as pool:
        codes = list(pool.map(lambda _: post(client).status_code, range(3)))
    assert codes == [200, 200, 200]
    assert peak == 1


def test_refuses_a_public_address_without_a_key(monkeypatch):
    pytest.importorskip("uvicorn")
    monkeypatch.delenv("COHEREX_VLLM_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        main(["--host", "0.0.0.0"])


@pytest.mark.parametrize("host", ["x/health?", "x/#", "x?", "/health#", "a@b/health?"])
def test_host_header_cannot_bypass_the_key(host):
    client = make_client()
    assert client.get("/v1/models", headers={"Host": host}).status_code == 401
    assert post(client, headers={"Host": host}).status_code == 401


def test_unknown_paths_need_the_key_too():
    client = make_client()
    for path in ("/", "/health/", "//v1/models", "/V1/models"):
        assert client.get(path).status_code == 401


def test_oversized_uploads_stop_before_the_model():
    calls = []
    client = make_client(lambda *args: calls.append(args) or "text")
    assert post(client, b"x" * 2_100_000).status_code == 413

    def endless():
        yield (
            b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n'
        )
        for _ in range(50):
            yield b"x" * 100_000

    chunked = client.post(
        "/v1/audio/transcriptions",
        headers={**AUTH, "Content-Type": "multipart/form-data; boundary=b"},
        content=endless(),
    )
    assert chunked.status_code == 413
    assert calls == []
