"""Cohere Transcribe 2.0 support, tested with fakes (no model downloads)."""
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("pyannote.audio")
pytest.importorskip("soundfile")
pytest.importorskip("httpx")

from coherex import asr, vllm_backend  # noqa: E402

V1 = "CohereLabs/cohere-transcribe-arabic-07-2026"
V2 = "CohereLabs/cohere-transcribe-2.0"
NANO = "CohereLabs/cohere-transcribe-2.0-nano"


class Inputs(dict):
    def to(self, device, dtype=None):
        return self


class FakeProcessor:
    def __init__(self):
        self.calls = []

    def __call__(self, waveforms, **kwargs):
        self.calls.append(("v1", kwargs))
        return Inputs(audio_chunk_index=[(i, None) for i in range(len(waveforms))])

    def apply_transcription_request(self, waveforms, **kwargs):
        self.calls.append(("v2", kwargs))
        return Inputs(audio_chunk_index=[(i, None) for i in range(len(waveforms))])

    def decode(self, outputs, **kwargs):
        self.calls.append(("decode", kwargs))
        return [f" text {i} " for i in range(len(kwargs["audio_chunk_index"]))]


class FakeModel:
    dtype = torch.float32

    def __init__(self, model_type, **config):
        self.config = SimpleNamespace(model_type=model_type, **config)

    def generate(self, **kwargs):
        return "tokens"

    def to(self, device):
        return self

    def eval(self):
        return self


def fake_checkpoint(monkeypatch, model_type, **config):
    """Make every from_pretrained in asr.py return fakes of this model type."""
    processor, model = FakeProcessor(), FakeModel(model_type, **config)
    loader = SimpleNamespace(from_pretrained=lambda *a, **k: model)
    monkeypatch.setattr(asr, "_read_model_type", lambda *a, **k: model_type)
    monkeypatch.setattr(asr, "AutoProcessor", SimpleNamespace(from_pretrained=lambda *a, **k: processor))
    if model_type == "cohere_asr_v2":
        monkeypatch.setattr(transformers, "CohereAsrV2ForConditionalGeneration", loader, raising=False)
    else:
        monkeypatch.setattr(asr, "CohereAsrForConditionalGeneration", loader)
    return processor


def load(name, **options):
    return asr.load_model(name, vad_model=object(), asr_options=options)


WAVES = [np.zeros(16000, dtype=np.float32)] * 2


@pytest.mark.parametrize("name", [V2, NANO])
def test_v2_uses_transcription_request(monkeypatch, name):
    processor = fake_checkpoint(monkeypatch, "cohere_asr_v2")
    assert load(name).transcribe_batch(WAVES, "ar") == ["text 0", "text 1"]
    assert processor.calls[0] == ("v2", {"language": "ar", "transcript_mode": "verbatim"})
    # 2.0's decode() reads the language from the tokens and takes no `language`.
    assert "language" not in processor.calls[1][1]


def test_v2_clean_mode(monkeypatch):
    processor = fake_checkpoint(monkeypatch, "cohere_asr_v2")
    load(V2, transcript_mode="clean").transcribe_batch(WAVES, "ar")
    assert processor.calls[0][1]["transcript_mode"] == "clean"


def test_v2_validates_language_although_config_lists_none(monkeypatch):
    fake_checkpoint(monkeypatch, "cohere_asr_v2")
    pipeline = load(V2)
    assert pipeline.supported_languages == asr.DEFAULT_SUPPORTED_LANGUAGES
    with pytest.raises(ValueError, match="Unsupported language 'xx'"):
        pipeline._validate_language("xx")


def test_v1_path_is_unchanged(monkeypatch):
    processor = fake_checkpoint(monkeypatch, "cohere_asr", supported_languages=["en", "ar"])
    pipeline = load(V1, punctuation=False)
    assert pipeline.supported_languages == ["en", "ar"]
    assert pipeline.transcribe_batch(WAVES, "ar") == ["text 0", "text 1"]
    kind, kwargs = processor.calls[0]
    assert kind == "v1"
    assert kwargs["language"] == "ar" and kwargs["punctuation"] is False
    assert "transcript_mode" not in kwargs
    assert processor.calls[1][1]["language"] == "ar"


def test_v2_rejects_punctuation_off(monkeypatch):
    fake_checkpoint(monkeypatch, "cohere_asr_v2")
    with pytest.raises(ValueError, match="punctuation"):
        load(V2, punctuation=False)


def test_v1_rejects_transcript_mode(monkeypatch):
    fake_checkpoint(monkeypatch, "cohere_asr")
    with pytest.raises(ValueError, match="transcript_mode"):
        load(V1, transcript_mode="clean")


def test_invalid_transcript_mode(monkeypatch):
    fake_checkpoint(monkeypatch, "cohere_asr_v2")
    with pytest.raises(ValueError, match="verbatim"):
        load(V2, transcript_mode="tidy")


def test_v2_on_old_transformers_says_what_to_install(monkeypatch):
    monkeypatch.setattr(asr, "_read_model_type", lambda *a, **k: "cohere_asr_v2")
    # None in __dict__ would import fine, so hide the name whatever version is installed.
    monkeypatch.setattr(asr, "transformers", SimpleNamespace(__version__="5.4.0"))
    with pytest.raises(RuntimeError, match=r"transformers>=5\.27\.0"):
        load(V2)


def test_read_model_type_works_for_unregistered_architectures(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type": "cohere_asr_v2"}')
    assert asr._read_model_type(str(tmp_path)) == "cohere_asr_v2"


def test_managed_vllm_server_uses_the_vllm_repo(monkeypatch):
    started = []

    class FakeServer:
        base_url = "http://127.0.0.1:1"

        def __init__(self, model, **kwargs):
            started.append(model)

        def start(self):
            return self

        def stop(self):
            pass

    monkeypatch.setattr(vllm_backend, "ManagedVLLMServer", FakeServer)
    assert asr._build_vllm_backend(V2, None, None, None).model == V2 + "-vllm"
    assert asr._build_vllm_backend(V1, None, None, None).model == V1
    assert asr._build_vllm_backend(NANO, None, None, None).model == NANO + "-vllm"
    assert started == [V2 + "-vllm", V1, NANO + "-vllm"]
    # A server the user runs may serve any name, so it is passed through.
    assert asr._build_vllm_backend(V2, "http://x", None, None).model == V2


@pytest.mark.parametrize("mode", [None, "clean"])
def test_vllm_request_sends_transcript_mode_only_when_set(mode):
    sent = {}

    def post(url, headers, files, data):
        sent.update(data)
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"text": " hi "})

    backend = vllm_backend.VLLMBackend("http://x", "cohere", transcript_mode=mode)
    backend._client = SimpleNamespace(post=post)
    assert backend.transcribe_batch(WAVES[:1], "ar") == ["hi"]
    expected = {"model": "cohere", "language": "ar"}
    if mode:
        expected["transcript_mode"] = mode
    assert sent == expected


@pytest.mark.parametrize("name", [V2, NANO])
def test_vllm_v2_rejects_punctuation_off(name):
    with pytest.raises(ValueError, match="punctuation"):
        asr.load_model(name + "-vllm", backend="vllm", vllm_url="http://x",
                       vad_model=object(), asr_options={"punctuation": False})
