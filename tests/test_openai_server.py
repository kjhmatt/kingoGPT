import json
import unittest

from fastapi.testclient import TestClient

from kingogpt.openai_server import ServerSettings, create_app


class FakeProvider:
    def __init__(self, answer="hello from kingogpt", chunks=None):
        self.answer = answer
        self.chunks = chunks
        self.calls = []

    def complete(self, prompt, instruction=None, on_chunk=None):
        self.calls.append({"prompt": prompt, "instruction": instruction})
        if on_chunk is not None:
            for chunk in self.chunks or [self.answer]:
                on_chunk(chunk)
        return self.answer


def client_for(provider, *, api_key=None):
    settings = ServerSettings(api_key=api_key, model_id="kingogpt-test")
    return TestClient(create_app(settings=settings, provider=provider))


class ModelsAndHealthTests(unittest.TestCase):
    def test_health_does_not_require_api_key(self):
        with client_for(FakeProvider(), api_key="secret") as client:
            response = client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok", "model": "kingogpt-test"})

    def test_models_uses_openai_list_shape(self):
        with client_for(FakeProvider()) as client:
            response = client.get("/v1/models")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["object"], "list")
        self.assertEqual(response.json()["data"][0]["id"], "kingogpt-test")

    def test_api_key_is_enforced(self):
        with client_for(FakeProvider(), api_key="secret") as client:
            denied = client.get("/v1/models")
            allowed = client.get("/v1/models", headers={"Authorization": "Bearer secret"})
        self.assertEqual(denied.status_code, 401)
        self.assertEqual(denied.json()["error"]["code"], "invalid_api_key")
        self.assertEqual(allowed.status_code, 200)


class ChatCompletionTests(unittest.TestCase):
    def test_basic_chat_completion(self):
        provider = FakeProvider("answer")
        with client_for(provider) as client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "kingogpt-test",
                    "messages": [
                        {"role": "system", "content": "be brief"},
                        {"role": "user", "content": "hello"},
                    ],
                },
            )
        payload = response.json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["object"], "chat.completion")
        self.assertEqual(payload["choices"][0]["message"]["content"], "answer")
        self.assertEqual(payload["choices"][0]["finish_reason"], "stop")
        self.assertIn("SYSTEM\nbe brief", provider.calls[0]["prompt"])
        self.assertIn("USER\nhello", provider.calls[0]["prompt"])

    def test_unknown_model_returns_openai_error(self):
        with client_for(FakeProvider()) as client:
            response = client.post(
                "/v1/chat/completions",
                json={"model": "wrong", "messages": [{"role": "user", "content": "hi"}]},
            )
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["error"]["code"], "model_not_found")

    def test_function_tool_call(self):
        provider = FakeProvider(
            json.dumps(
                {"type": "tool_call", "name": "weather", "arguments": {"city": "Seoul"}}
            )
        )
        tool = {
            "type": "function",
            "function": {
                "name": "weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
        with client_for(provider) as client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "kingogpt-test",
                    "messages": [{"role": "user", "content": "weather?"}],
                    "tools": [tool],
                },
            )
        choice = response.json()["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["tool_calls"][0]["function"]["name"], "weather")
        self.assertEqual(
            json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]),
            {"city": "Seoul"},
        )
        self.assertIsNone(provider.calls[0]["instruction"])
        self.assertIn("Parameters JSON schema", provider.calls[0]["prompt"])

    def test_tool_result_follow_up_is_rendered(self):
        provider = FakeProvider("final answer")
        with client_for(provider) as client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "kingogpt-test",
                    "messages": [
                        {"role": "user", "content": "weather?"},
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "weather", "arguments": '{"city":"Seoul"}'},
                                }
                            ],
                        },
                        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
                    ],
                },
            )
        self.assertEqual(response.status_code, 200)
        self.assertIn("TOOL RESULT call_1\nsunny", provider.calls[0]["prompt"])

    def test_streaming_chat_completion(self):
        provider = FakeProvider("hello", chunks=["hel", "lo"])
        with client_for(provider) as client:
            with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "kingogpt-test",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            ) as response:
                lines = [line for line in response.iter_lines() if line]
        self.assertEqual(response.status_code, 200)
        self.assertEqual(lines[-1], "data: [DONE]")
        payloads = [json.loads(line[6:]) for line in lines[:-1]]
        content = "".join(
            item["choices"][0]["delta"].get("content", "")
            for item in payloads
            if item.get("choices")
        )
        self.assertEqual(content, "hello")
        self.assertIn("usage", payloads[-1])


class ResponsesAPITests(unittest.TestCase):
    def test_string_input_returns_output_text(self):
        provider = FakeProvider("response answer")
        with client_for(provider) as client:
            response = client.post(
                "/v1/responses",
                json={"model": "kingogpt-test", "input": "hello"},
            )
        payload = response.json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["object"], "response")
        self.assertEqual(payload["status"], "completed")
        self.assertEqual(payload["output"][0]["type"], "message")
        self.assertEqual(payload["output"][0]["content"][0]["text"], "response answer")
        self.assertEqual(payload["usage"]["total_tokens"], payload["usage"]["input_tokens"] + payload["usage"]["output_tokens"])

    def test_flat_function_tool_returns_function_call(self):
        provider = FakeProvider(
            json.dumps({"type": "tool_call", "name": "lookup", "arguments": {"q": "x"}})
        )
        with client_for(provider) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "kingogpt-test",
                    "input": "look it up",
                    "tools": [
                        {
                            "type": "function",
                            "name": "lookup",
                            "description": "Lookup a value",
                            "parameters": {
                                "type": "object",
                                "properties": {"q": {"type": "string"}},
                                "required": ["q"],
                            },
                        }
                    ],
                },
            )
        item = response.json()["output"][0]
        self.assertEqual(item["type"], "function_call")
        self.assertEqual(item["name"], "lookup")
        self.assertEqual(json.loads(item["arguments"]), {"q": "x"})

    def test_function_call_output_follow_up(self):
        provider = FakeProvider("done")
        with client_for(provider) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "kingogpt-test",
                    "input": [
                        {
                            "type": "function_call",
                            "call_id": "call_1",
                            "name": "lookup",
                            "arguments": '{"q":"x"}',
                        },
                        {"type": "function_call_output", "call_id": "call_1", "output": "result"},
                    ],
                },
            )
        self.assertEqual(response.status_code, 200)
        self.assertIn("TOOL RESULT call_1\nresult", provider.calls[0]["prompt"])

    def test_streaming_response_events(self):
        provider = FakeProvider("hello", chunks=["he", "llo"])
        with client_for(provider) as client:
            with client.stream(
                "POST",
                "/v1/responses",
                json={"model": "kingogpt-test", "input": "hi", "stream": True},
            ) as response:
                lines = [line for line in response.iter_lines() if line]
        self.assertEqual(response.status_code, 200)
        event_names = [line[7:] for line in lines if line.startswith("event: ")]
        self.assertEqual(event_names[0], "response.created")
        self.assertIn("response.output_text.delta", event_names)
        self.assertEqual(event_names[-1], "response.completed")
        data = [json.loads(line[6:]) for line in lines if line.startswith("data: ")]
        deltas = [item["delta"] for item in data if item["type"] == "response.output_text.delta"]
        self.assertEqual( "hello", "".join(deltas))


class MultiModelAndSingleSessionTests(unittest.TestCase):
    def test_default_server_exposes_individual_v2_models_and_rejects_kingogpt(self):
        with TestClient(create_app(provider=FakeProvider("ok"))) as client:
            models_resp = client.get("/v1/models")
            self.assertEqual(models_resp.status_code, 200)
            model_ids = [item["id"] for item in models_resp.json()["data"]]
            for expected in ("gpt-6.1-sol", "gpt-6.1-terra", "gpt-6-luna", "gpt-4.1", "gpt-5.2", "deep-research"):
                self.assertIn(expected, model_ids)
            self.assertNotIn("kingogpt", model_ids)

            rejected = client.post(
                "/v1/chat/completions",
                json={"model": "kingogpt", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(rejected.status_code, 404)
            self.assertEqual(rejected.json()["error"]["code"], "model_not_found")

            for alias, canonical in [
                ("gpt-6.1-sol", "gpt-6.1-sol"),
                ("6.1-terra", "gpt-6.1-terra"),
                ("luna", "gpt-6-luna"),
                ("gpt-4.1", "gpt-4.1"),
                ("gpt-5.2", "gpt-5.2"),
            ]:
                ok = client.post(
                    "/v1/chat/completions",
                    json={"model": alias, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(ok.status_code, 200, alias)
                self.assertEqual(ok.json()["model"], canonical)

            # Verify root routes without /v1 prefix also work identically
            self.assertEqual(client.get("/").status_code, 200)
            self.assertEqual(client.get("/models").status_code, 200)
            self.assertEqual(client.get("/models/gpt-6.1-sol").status_code, 200)
            no_v1_chat = client.post(
                "/chat/completions",
                json={"model": "gpt-6.1-sol", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(no_v1_chat.status_code, 200)
            no_v1_resp = client.post(
                "/responses",
                json={"model": "gpt-6.1-sol", "input": "hi"},
            )
            self.assertEqual(no_v1_resp.status_code, 200)
            self.assertEqual(client.post("/chat/reset").status_code, 200)

    def test_provider_reuses_one_thread_per_server_run_and_resets_on_new_run(self):
        from unittest.mock import patch
        from kingogpt import async_transport
        from kingogpt.openai_server import KingoGPTProvider

        sent_calls = []

        async def fake_chat_via_api(token, user, prompt, args, **kwargs):
            sent_calls.append({"prompt": prompt, **kwargs})
            on_ids = kwargs.get("on_identifiers")
            tid = kwargs.get("chat_thread_id") or 55501
            if on_ids:
                on_ids(14, tid)
            return f"reply-{len(sent_calls)}"

        fake_chat_via_api.__module__ = "kingogpt.async_transport"

        provider_run1 = KingoGPTProvider(ServerSettings())
        with patch.object(provider_run1, "_credentials", return_value=({}, "tok", {}, {"id": 1})), \
             patch.object(async_transport, "chat_via_api", fake_chat_via_api), \
             TestClient(create_app(settings=ServerSettings(), provider=provider_run1)) as client:
            r1 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-6.1-sol",
                    "messages": [
                        {"role": "system", "content": "친절하게 답변해"},
                        {"role": "user", "content": "첫 번째 질문"},
                    ],
                },
            )
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(provider_run1.active_chat_thread_id, 55501)

            r2 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-6.1-terra",
                    "messages": [
                        {"role": "system", "content": "친절하게 답변해"},
                        {"role": "user", "content": "첫 번째 질문"},
                        {"role": "assistant", "content": "reply-1"},
                        {"role": "user", "content": "두 번째 질문"},
                    ],
                },
            )
            self.assertEqual(r2.status_code, 200)

            r3 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-6-luna",
                    "messages": [{"role": "user", "content": "세 번째 질문"}],
                },
            )
            self.assertEqual(r3.status_code, 200)

            self.assertNotIn("chat_thread_id", sent_calls[0])
            self.assertEqual(sent_calls[0]["prompt"], "첫 번째 질문")
            self.assertEqual(sent_calls[0]["instruction"], "친절하게 답변해")
            self.assertEqual(sent_calls[0]["model_spec"].deployment_name, "gpt-6.1-sol")

            self.assertEqual(sent_calls[1]["chat_thread_id"], 55501)
            self.assertEqual(sent_calls[1]["prompt"], "두 번째 질문")
            self.assertIsNone(sent_calls[1]["instruction"])
            self.assertEqual(sent_calls[1]["model_spec"].deployment_name, "gpt-6.1-terra")

            self.assertEqual(sent_calls[2]["chat_thread_id"], 55501)
            self.assertEqual(sent_calls[2]["prompt"], "세 번째 질문")
            self.assertEqual(sent_calls[2]["model_spec"].deployment_name, "gpt-6-luna")

            reset_resp = client.post("/v1/chat/reset")
            self.assertEqual(reset_resp.status_code, 200)
            self.assertEqual(reset_resp.json()["previous_chat_thread_id"], 55501)
            self.assertIsNone(provider_run1.active_chat_thread_id)

        # Tool calls also reuse the active chat_thread_id instead of opening a new chat every turn
        tool_calls_seen = []

        async def fake_tool_chat(token, user, prompt, args, **kwargs):
            tool_calls_seen.append(kwargs.get("chat_thread_id"))
            on_ids = kwargs.get("on_identifiers")
            tid = kwargs.get("chat_thread_id") or 77701
            if on_ids:
                on_ids(14, tid)
            return '{"tools":[],"operation":"finish","answer":"done"}'

        fake_tool_chat.__module__ = "kingogpt.async_transport"
        provider_tools = KingoGPTProvider(ServerSettings())
        tool_def = {
            "type": "function",
            "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}},
        }
        with patch.object(provider_tools, "_credentials", return_value=({}, "tok", {}, {"id": 1})), \
             patch.object(async_transport, "chat_via_api", fake_tool_chat), \
             TestClient(create_app(settings=ServerSettings(), provider=provider_tools)) as tclient:
            t1 = tclient.post(
                "/v1/chat/completions",
                json={"model": "gpt-6.1-sol", "messages": [{"role": "user", "content": "1"}], "tools": [tool_def]},
            )
            t2 = tclient.post(
                "/v1/chat/completions",
                json={"model": "gpt-6.1-sol", "messages": [{"role": "user", "content": "2"}], "tools": [tool_def]},
            )
            self.assertEqual(t1.status_code, 200)
            self.assertEqual(t2.status_code, 200)
            self.assertEqual(tool_calls_seen, [None, 77701])
            self.assertEqual(provider_tools.active_chat_thread_id, 77701)

    def test_compact_delta_tool_prompt_shrinks_large_history_and_schemas(self):
        from kingogpt.tool_protocol import decision_prompt

        big_html = "<html>" + ("x" * 6000) + "</html>"
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "write",
                    "description": "Write file.\n" + ("Long doc line.\n" * 20),
                    "parameters": {
                        "$schema": "https://json-schema.org/draft/2020-12/schema",
                        "title": "FileWriteParams",
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "d" * 200},
                            "content": {"type": "string"},
                        },
                        "required": ["path", "content"],
                    },
                },
            }
        ]
        messages = [
            {"role": "system", "content": "You are goose."},
            {"role": "user", "content": "old task"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_old",
                        "type": "function",
                        "function": {"name": "write", "arguments": json.dumps({"path": "a.html", "content": big_html})},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_old", "content": "Created a.html"},
            {"role": "user", "content": "new task"},
            {"role": "tool", "tool_call_id": "call_new", "content": "FILE_AVAILABLE"},
        ]
        full_prompt = decision_prompt(messages, tools, None)
        compact_prompt = decision_prompt(messages, tools, None, compact=True, delta_only=True, omit_instructions=True)
        self.assertLess(len(compact_prompt), len(full_prompt) // 3)
        self.assertNotIn("old task", compact_prompt)
        self.assertNotIn("You are goose.", compact_prompt)
        self.assertIn("FILE_AVAILABLE", compact_prompt)

    def test_image_file_upload_and_auto_tool_plain_text_fallback(self):
        import base64
        with TestClient(create_app(provider=FakeProvider("안녕하세요! 일반 답변입니다."))) as client:
            # 1) /v1/files upload + file_id reference in chat completions
            up = client.post(
                "/v1/files",
                files={"file": ("sample.pdf", b"%PDF-1.4\nhello", "application/pdf")},
                data={"purpose": "assistants"},
            )
            self.assertEqual(up.status_code, 200)
            fid = up.json()["id"]

            r_file = client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-6.1-sol",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "요약해줘"},
                                {"type": "file", "file": {"file_id": fid}},
                            ],
                        }
                    ],
                },
            )
            self.assertEqual(r_file.status_code, 200)

            # 2) image_url data URI
            png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")
            r_img = client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-6.1-sol",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "이 이미지 설명해줘"},
                                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                            ],
                        }
                    ],
                },
            )
            self.assertEqual(r_img.status_code, 200)

            # 3) Tagged JSON decision object is extracted cleanly in Agent/Tool mode
            with TestClient(
                create_app(
                    provider=FakeProvider(
                        '파일을 확인하겠습니다.\n<decision>{"tools":[],"operation":"finish","answer":"확인 완료"}</decision>'
                    )
                )
            ) as tool_client:
                r_auto = tool_client.post(
                    "/v1/responses",
                    json={
                        "model": "gpt-6.1-sol",
                        "input": "확인해줘",
                        "tools": [
                            {
                                "type": "function",
                                "name": "read_file",
                                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                            }
                        ],
                        "tool_choice": "auto",
                    },
                )
                self.assertEqual(r_auto.status_code, 200)
                self.assertEqual(r_auto.json()["output"][0]["content"][0]["text"], "확인 완료")

            # 4) SSRF guard blocks localhost/private attachment URLs
            for blocked_url in (
                "http://127.0.0.1:8000/health",
                "http://localhost:8000/health",
                "http://169.254.169.254/latest/meta-data/",
            ):
                r_ssrf = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "gpt-6.1-sol",
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": "check"},
                                    {"type": "image_url", "image_url": {"url": blocked_url}},
                                ],
                            }
                        ],
                    },
                )
                self.assertEqual(r_ssrf.status_code, 400, blocked_url)
                self.assertIn("not allowed", r_ssrf.json()["error"]["message"])


if __name__ == "__main__":
    unittest.main()
