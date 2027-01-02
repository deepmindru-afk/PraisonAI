"""The sync and async methods of the media agents send the same request."""
import asyncio
from types import SimpleNamespace as NS

import pytest

from praisonaiagents.agent import audio_agent
from praisonaiagents.agent.audio_agent import AudioAgent
from praisonaiagents.agent.ocr_agent import OCRAgent
from praisonaiagents.agent.vision_agent import VisionAgent


class FakeLiteLLM:
    def __init__(self):
        self.sent = []

    def _reply(self, params):
        self.sent.append(params)
        page = NS(markdown="page")
        return NS(pages=[page, NS(), page], choices=[NS(message=NS(content="answer"))])

    def completion(self, **params):
        return self._reply(params)

    ocr = completion

    async def acompletion(self, **params):
        return self._reply(params)

    aocr = acompletion


def both(agent, sync_name, async_name, *args, **kwargs):
    agent._litellm = fake = FakeLiteLLM()
    results = [getattr(agent, sync_name)(*args, **dict(kwargs)),
               asyncio.run(getattr(agent, async_name)(*args, **dict(kwargs)))]
    assert len(fake.sent) == 2 and fake.sent[0] == fake.sent[1]
    assert list(fake.sent[0]) == list(fake.sent[1])
    return fake.sent[0], results


CONFIG = {"include_image_base64": True, "pages": [1], "image_limit": 5}


@pytest.mark.parametrize("config, options, expected", [
    ({}, {}, {}),
    (CONFIG, {}, CONFIG),
    (CONFIG, {"include_image_base64": False, "pages": [], "image_limit": 0},
     {"include_image_base64": False, "pages": [], "image_limit": 0}),
    (CONFIG, {"model": "other", "timeout": 3}, {**CONFIG, "model": "other", "timeout": 3}),
])
def test_ocr(config, options, expected):
    agent = OCRAgent(model="m", ocr=config, verbose=False)
    sent, _ = both(agent, "extract", "aextract", "http://x/a.pdf", **options)
    document = {"type": "document_url", "document_url": "http://x/a.pdf"}
    assert sent == {"model": "m", "document": document, **expected}


def test_ocr_text():
    _, texts = both(OCRAgent(model="m", verbose=False), "read", "aread", "http://x/a.png")
    assert texts == ["page\n\npage"] * 2


VISION = [
    {"prompt": "p"},
    {"prompt": "p", "detail": "low", "model": "other", "max_tokens": 7, "temperature": 0.5},
]


@pytest.mark.parametrize("model", ["gpt-4o", "gpt-6-luna"])
@pytest.mark.parametrize("options", VISION)
def test_vision(model, options):
    agent = VisionAgent(model=model, verbose=False, vision={"max_tokens": 99})
    sent, texts = both(agent, "analyze", "aanalyze", "http://x/a.png", **options)
    assert texts == ["answer", "answer"]
    assert [part["type"] for part in sent["messages"][0]["content"]] == ["text", "image_url"]
    images = ["http://x/a.png", "http://x/b.png"]
    sent, _ = both(agent, "compare", "acompare", images, **options)
    assert len(sent["messages"][0]["content"]) == 3
    with pytest.raises(ValueError, match="At least 2 images"):
        asyncio.run(agent.acompare(images[:1]))


def test_vision_default_prompts_differ_today():
    agent = VisionAgent(model="gpt-4o", verbose=False)
    agent._litellm = fake = FakeLiteLLM()
    agent.analyze("http://x/a.png")
    asyncio.run(agent.aanalyze("http://x/a.png"))
    agent.compare(["http://x/a.png"] * 2)
    asyncio.run(agent.acompare(["http://x/a.png"] * 2))
    prompts = [sent["messages"][0]["content"][0]["text"] for sent in fake.sent]
    assert prompts == [
        "Analyze this image in detail. Describe what you see, including objects, colors, "
        "composition, and any text or data present.",
        "Analyze this image in detail.",
        "Compare these 2 images. Describe their similarities and differences in detail.",
        "Compare these 2 images.",
    ]


@pytest.mark.parametrize("config, options, expected", [
    ({}, {}, {"voice": "alloy"}),
    ({"voice": "echo", "speed": 1.5, "response_format": "wav"}, {},
     {"voice": "echo", "speed": 1.5, "response_format": "wav"}),
    ({"speed": 1.5}, {"voice": "nova", "speed": 1.0, "response_format": "mp3", "instructions": "calm"},
     {"voice": "nova", "speed": 1.0, "response_format": "mp3", "instructions": "calm"}),
])
def test_speech(monkeypatch, tmp_path, config, options, expected):
    sent, saved = [], []
    reply = NS(stream_to_file=saved.append)

    def speech(litellm, **params):
        sent.append(params)
        return reply

    async def aspeech(litellm, **params):
        return speech(litellm, **params)

    monkeypatch.setattr(audio_agent, "speech", speech)
    monkeypatch.setattr(audio_agent, "aspeech", aspeech)
    agent = AudioAgent(model="m", audio=config, verbose=False)
    agent._litellm = object()
    target = tmp_path / "a.mp3"
    assert agent.speech("hi", output=str(target), **options) is reply
    assert asyncio.run(agent.aspeech("hi", output=str(target), **options)) is reply
    assert sent[0] == sent[1] == {"model": "m", "input": "hi", **expected}
    assert saved == [target, target]
