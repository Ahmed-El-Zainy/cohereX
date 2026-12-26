"""Small CPU speech server for Cohere Transcribe 2.0.

vLLM's CPU backend cannot run 2.0 on an 8GB box, while transformers can. This
serves the three vLLM endpoints the worker and ``nassakh --backend vllm`` use
(/health, /v1/models, /v1/audio/transcriptions), so either can point at it
unchanged.

It needs transformers>=5.27, so run it from its own virtual environment, not
the one that holds the custom vLLM build. See deploy/README.md.
"""

from __future__ import annotations

import argparse
import hmac
import io
import logging
import os
import threading
import time
import wave
from typing import Callable, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

logger = logging.getLogger("coherex_minutes.asr_server")

DEFAULT_MODEL = "CohereLabs/cohere-transcribe-2.0"
SAMPLE_RATE = 16_000
# The model takes up to 35s at once. The worker sends 30s chunks.
MAX_SECONDS = 35
# 35s of audio is 1.1MB; the rest allows for WAV and form headers.
MAX_BODY_BYTES = 2_000_000
MAX_NEW_TOKENS = 256
LANGUAGES = {
    "en", "fr", "de", "es", "it", "pt", "nl", "pl", "el", "ar", "ja", "zh", "vi", "ko",
}
TRANSCRIPT_MODES = {"verbatim", "clean"}

# (16-bit mono PCM at 16kHz, language, transcript mode) -> text
Transcriber = Callable[[bytes, str, str], str]


def read_pcm(data: bytes) -> bytes:
    """Return the samples of a 16kHz mono 16-bit WAV, or raise ValueError."""
    try:
        with wave.open(io.BytesIO(data)) as wav:
            shape = (wav.getframerate(), wav.getnchannels(), wav.getsampwidth())
            pcm = wav.readframes(MAX_SECONDS * SAMPLE_RATE + 1)
    except (wave.Error, EOFError) as exc:
        raise ValueError("The file is not a readable PCM WAV.") from exc
    if shape != (SAMPLE_RATE, 1, 2):
        raise ValueError("Audio must be a 16kHz mono 16-bit WAV.")
    if not pcm:
        raise ValueError("The file contains no audio.")
    if len(pcm) > MAX_SECONDS * SAMPLE_RATE * 2:
        raise ValueError(f"Audio must be at most {MAX_SECONDS} seconds long.")
    return pcm


class Guard:
    """Check the key and the upload size before any of the body is parsed.

    Works on the raw ASGI path: ``request.url`` is rebuilt from the Host header,
    which the caller controls. Everything except /health needs the key.
    """

    def __init__(self, app, api_key: str):
        self.app = app
        self.expected = f"Bearer {api_key}".encode() if api_key else None

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] == "/health":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        if self.expected and not hmac.compare_digest(
            headers.get(b"authorization", b""), self.expected
        ):
            return await JSONResponse({"error": "Unauthorized"}, 401)(scope, receive, send)
        length = headers.get(b"content-length", b"0")
        if not length.isdigit() or int(length) > MAX_BODY_BYTES:
            return await JSONResponse({"error": "The upload is too large."}, 413)(
                scope, receive, send
            )
        received = 0

        # A chunked upload declares no length, so count what actually arrives.
        async def limited_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > MAX_BODY_BYTES:
                raise HTTPException(413, "The upload is too large.")
            return message

        await self.app(scope, limited_receive, send)


def create_app(transcribe: Transcriber, model_name: str, api_key: str = "") -> FastAPI:
    app = FastAPI(title="Nassakh speech server", docs_url=None, redoc_url=None, openapi_url=None)
    # One request at a time: parallel ones would add memory without adding speed.
    lock = threading.Lock()

    app.add_middleware(Guard, api_key=api_key)

    @app.get("/health")
    def health():
        return {}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model"}]}

    # A plain function, so FastAPI runs it in a thread and /health keeps answering.
    @app.post("/v1/audio/transcriptions")
    def transcriptions(
        file: UploadFile = File(...),
        model: str = Form(...),
        language: str = Form(...),
        transcript_mode: str = Form("verbatim"),
    ):
        # Catches a worker still configured for a different model.
        if model != model_name:
            raise HTTPException(404, f"Model {model!r} is not served here; this is {model_name!r}.")
        if language not in LANGUAGES:
            raise HTTPException(400, f"Unsupported language: {language!r}.")
        if transcript_mode not in TRANSCRIPT_MODES:
            raise HTTPException(400, f"Unsupported transcript_mode: {transcript_mode!r}.")
        try:
            pcm = read_pcm(file.file.read())
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        with lock:
            started = time.monotonic()
            text = transcribe(pcm, language, transcript_mode)
        logger.info(
            "Transcribed %.1fs of audio in %.1fs",
            len(pcm) / 2 / SAMPLE_RATE, time.monotonic() - started,
        )
        return {"text": text}

    return app


def load_transcriber(model_name: str, dtype: str = "bfloat16") -> Transcriber:
    """Load the model on the CPU. Heavy imports stay here so tests avoid them."""
    import numpy as np
    import torch
    from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration

    processor = AutoProcessor.from_pretrained(model_name)
    model = CohereAsrV2ForConditionalGeneration.from_pretrained(
        model_name, dtype=getattr(torch, dtype)
    ).eval()

    def transcribe(pcm: bytes, language: str, transcript_mode: str) -> str:
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        inputs = processor.apply_transcription_request(
            [audio], language=language, transcript_mode=transcript_mode
        )
        audio_chunk_index = inputs.get("audio_chunk_index")
        inputs = inputs.to("cpu", dtype=model.dtype)
        with torch.inference_mode():
            outputs = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS)
        text = processor.decode(
            outputs, skip_special_tokens=True, audio_chunk_index=audio_chunk_index
        )
        return (text if isinstance(text, str) else " ".join(text)).strip()

    return transcribe


def main(argv: Optional[list[str]] = None) -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=os.environ.get("COHEREX_VLLM_MODEL") or DEFAULT_MODEL)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--dtype", choices=("bfloat16", "float32"), default="bfloat16",
        help="float32 is faster on CPUs without bfloat16 support but needs about twice the memory",
    )
    args = parser.parse_args(argv)
    # Taken from the environment only, so the key never shows in the process list.
    api_key = os.environ.get("COHEREX_VLLM_API_KEY", "")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not api_key and args.host not in ("127.0.0.1", "localhost", "::1"):
        parser.error("Set COHEREX_VLLM_API_KEY before listening on a public address.")

    # Load before listening, so /health answers only once the model is ready.
    logger.info("Loading %s (%s)", args.model, args.dtype)
    transcribe = load_transcriber(args.model, args.dtype)
    logger.info("Model ready")
    uvicorn.run(create_app(transcribe, args.model, api_key), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
