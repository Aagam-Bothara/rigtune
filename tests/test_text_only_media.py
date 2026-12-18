"""A text-only profile refuses media before local or remote routing, regardless of how it was selected."""

import json

import pytest

from rigtune.serve.proxy import media_refusal
from tests.test_cache_and_pipeline import _profile


@pytest.fixture
def profile(hw_a100, spec, prepared_vllm):
    pick = _profile(hw_a100, spec, prepared_vllm)
    pick.config = pick.config.model_copy(update={"text_only": True})
    return pick


def check(profile, path, body):
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()
    response = media_refusal(profile, "POST", path, raw)
    assert response is not None and response.status_code == 400
    error = json.loads(response.body)["error"]
    assert error["code"] == "text_only" and "served text-only" in error["message"]
    assert "failed" not in error["message"] and "PRIVATE" not in error["message"]


@pytest.mark.parametrize("part", [
    {"type": "image_url", "image_url": {"url": "PRIVATE"}},
    {"image_url": "PRIVATE"}, {"audio_url": "PRIVATE"}, {"video_url": "PRIVATE"},
    {"input_audio": {"format": "wav", "data": "PRIVATE"}},
    {"type": "image_pil"}, {"type": "audio"}, {"type": "video_embeds"},
    {"image_embeds": None, "uuid": "cached"}, {"audio_embeds": "PRIVATE"},
    {"type": "text", "video_embeds": "PRIVATE", "uuid": "cached"},
    {"type": [], "image_url": "PRIVATE"},
])
def test_chat_aliases_and_implicit_media(profile, part):
    check(profile, "./chat//completions/", {"messages": [{"role": "user", "content": [part]}]})


@pytest.mark.parametrize("path,body", [
    ("chat/completions/batch", {"messages": [[{"content": [{"image_url": "PRIVATE"}]}]]}),
    ("chat/completions", {"messages": [{"content": {"type": "audio_url"}}]}),
    ("chat/completions", {"messages": [{"audio": {"id": "PRIVATE"}}]}),
    ("chat/completions", {"messages": [], "modalities": ["text", "audio"]}),
    ("messages", {"messages": [{"content": [{"type": "tool_result", "content": [{"type": "image"}]}]}]}),
    ("responses", {"input": [{"role": "user", "content": [{"type": "input_image", "file_id": "PRIVATE"}]}]}),
    ("responses", {"input": [{"type": "input_audio", "input_audio": {"data": "PRIVATE"}}]}),
    ("responses", {"input": [{"type": "function_call_output", "output": [{"type": "input_video"}]}]}),
    ("responses/render", {"input": [{"content": [{"type": "input_image"}]}]}),
    ("responses", {"input": [{"type": "input_file", "file_data": "data:image/jpeg;base64,PRIVATE"}]}),
    ("embeddings", {"input": [{"role": "user", "content": [{"image_url": "PRIVATE"}]}]}),
    ("completions", {"prompt": "read", "multi_modal_data": {"image": "PRIVATE"}}),
    ("audio/transcriptions", b"--multipart PRIVATE"),
    ("audio/translations", b"--multipart PRIVATE"),
])
def test_other_inference_surfaces(profile, path, body):
    check(profile, path, body)


@pytest.mark.parametrize("body", [
    {"messages": [{"content": "Read the text data:image/png;base64,AAAA"}, {"content": [{"type": "text",
        "text": "image_url"}]}]},
    {"messages": [{"role": "assistant", "audio": None, "content": None, "tool_calls": []}]},
    {"messages": [{"content": [{"type": "tool_use", "input": {"image_url": "a string"}}]}]},
    {"input": "hello", "metadata": {"audio": "file"}, "include": ["message.input_image.image_url"]},
    {"input": [{"content": [{"type": "input_text", "text": "a video"}]}], "modalities": ["text"]},
    {"input": [4, 5, 1], "tools": [{"parameters": {"properties": {"video": {"type": "string"}}}}]},
    {"messages": [None, {"content": [3, {"type": []}, {"type": {}}, None]}]},
    {"messages": [{"content": [{"type": "input_file", "file_data": "data:text/plain;base64,AAAA"}]}]},
])
def test_plain_text_tool_arguments_and_malformed_tags_are_not_media(profile, body):
    for path in ("chat/completions", "responses"):
        assert media_refusal(profile, "POST", path, json.dumps(body).encode()) is None


def test_profile_and_method_scoping(profile):
    raw = b'{"input":[{"type":"input_image"}]}'
    assert media_refusal(profile, "GET", "responses", raw) is None
    profile.config = profile.config.model_copy(update={"text_only": False})
    assert media_refusal(profile, "POST", "responses", raw) is None
    assert media_refusal(profile, "POST", "audio/translations", raw) is None


def test_computer_output_and_inline_file_url(profile):
    check(profile, "responses", {"input": [{"type": "computer_call_output",
                                            "output": {"type": "computer_screenshot", "file_id": "PRIVATE"}}]})
    check(profile, "responses", {"input": [{"type": "input_file", "file_url": "data:audio/wav;base64,PRIVATE"}]})


def test_too_deep_to_check_never_reaches_the_engine(profile):
    raw = b'{"messages":' + b'[' * 5000 + b'{"image_url":"PRIVATE"}' + b']' * 5000 + b'}'
    response = media_refusal(profile, "POST", "chat/completions", raw)
    assert response is not None and response.status_code == 400
    assert b"PRIVATE" not in response.body


@pytest.mark.parametrize("body", [
    {"data_1": {"content": [{"type": "image_url", "image_url": "PRIVATE"}]}, "data_2": "text"},
    {"data_1": "text", "data_2": [{"content": [{"image_url": "PRIVATE"}]}]},
    {"input": [{"file_data": "  \tdata:image/png;base64,PRIVATE"}]},
    {"input": [{"file_url": "   data:audio/wav;base64,PRIVATE"}]},
])
def test_media_in_score_pairs_and_padded_data_urls(profile, body):
    check(profile, "score" if "data_1" in body else "responses", body)
