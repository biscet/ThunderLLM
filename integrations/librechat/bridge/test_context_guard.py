import copy
import importlib.util
import json
import pathlib
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from qwen_reasoning import QwenContextError, guard_qwen_context, normalize_request
spec = importlib.util.spec_from_file_location('staged_bridge', HERE / 'bridge.py')
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)


def request_payload(**overrides):
    p = {'model': 'qwen3.8-27b-q6k', 'max_tokens': 32768,
         'reasoning_effort': 'xhigh', 'messages': [{'role': 'user', 'content': 'Synthetic question'}]}
    p.update(overrides)
    return normalize_request(p)


class BudgetTests(unittest.TestCase):
    def test_exact_remaining_and_answer_reserve(self):
        p = request_payload()
        r = guard_qwen_context(p, 65536, 60000)
        self.assertEqual(r['max_tokens'], 5504)
        self.assertEqual(r['reasoning_budget_tokens'], 4112)
        self.assertEqual(r['reasoning_effort'], 'xhigh')
        self.assertEqual(p['max_tokens'], 32768)
        self.assertNotIn('reasoning_budget_tokens', p)

    def test_all_native_efforts_sampler_and_tools_unchanged(self):
        for effort in ('low', 'medium', 'xhigh'):
            p = request_payload(reasoning_effort=effort, temperature=.31, top_p=.73, seed=42,
                tools=[{'type': 'function', 'function': {'name': 'search', 'parameters': {'type': 'object'}}}])
            r = guard_qwen_context(p, 131072, 120)
            self.assertEqual(r['reasoning_budget_tokens'], 30704)
            for key in p:
                self.assertEqual(r[key], p[key], key)

    def test_smaller_reasoning_budgets_zero_and_alias_preserved(self):
        for field in ('reasoning_budget_tokens', 'thinking_budget_tokens'):
            for value in (0, 50, 1024):
                r = guard_qwen_context(request_payload(**{field: value}), 65536, 100)
                self.assertEqual(r['reasoning_budget_tokens'], value)
                self.assertEqual(r[field], value)
        r = guard_qwen_context(request_payload(reasoning_budget_tokens=-1), 65536, 100)
        self.assertEqual(r['reasoning_budget_tokens'], 30704)

    def test_output_aliases_cannot_bypass_clamp_or_increase_explicit_limit(self):
        r = guard_qwen_context(request_payload(max_completion_tokens=1000, n_predict=2000), 65536, 100)
        self.assertEqual([r[k] for k in ('max_tokens', 'max_completion_tokens', 'n_predict')], [1000]*3)
        self.assertEqual(r['reasoning_budget_tokens'], 734)

    def test_small_output_budget_reserves_visible_answer(self):
        for cap in (32, 64, 512, 2048):
            r = guard_qwen_context(request_payload(max_tokens=cap), 65536, 100)
            self.assertEqual(r['max_tokens'], cap)
            self.assertLessEqual(r['reasoning_budget_tokens'], cap - 32)
        with self.assertRaisesRegex(QwenContextError, '32'):
            guard_qwen_context(request_payload(max_tokens=31), 65536, 100)

    def test_none_off_do_not_invent_reasoning_or_increase_small_cap(self):
        for effort in ('none', 'off'):
            p = request_payload(reasoning_effort=effort, max_tokens=1)
            r = guard_qwen_context(p, 65536, 100)
            self.assertEqual(r, p)
            self.assertFalse(r['chat_template_kwargs']['enable_thinking'])
            self.assertNotIn('reasoning_budget_tokens', r)

    def test_oversized_input_fails_without_mutating_messages(self):
        p = request_payload(); before = copy.deepcopy(p)
        for count in (65473, 65536, 99999):
            with self.assertRaises(QwenContextError) as e:
                guard_qwen_context(p, 65536, count)
            self.assertEqual(e.exception.code, 'context_length_exceeded')
        self.assertEqual(p, before)

    def test_zero_invalid_counts_fail_closed(self):
        for ctx, count in [(65536, 0), (65536, True), (None, 3), (0, 3), (65536, '100')]:
            with self.assertRaises(QwenContextError):
                guard_qwen_context(request_payload(), ctx, count)

    def test_invalid_numeric_limits_fail_closed(self):
        for field in ('max_tokens', 'max_completion_tokens', 'n_predict', 'reasoning_budget_tokens'):
            for value in (True, '128', -2, None):
                with self.assertRaises(QwenContextError):
                    guard_qwen_context(request_payload(**{field: value}), 65536, 100)

    def test_other_models_untouched_no_count_calls(self):
        for model in ('whittle-qwen-3.8-35b-a3b', 'qwen3.8-27b-obliterated-v3-q5km', 'sft-nemotron-14b'):
            p = request_payload(model=model)
            self.assertIs(bridge.apply_qwen_context_guard(p, lambda *a: self.fail('must not count')), p)

    def test_missing_output_honors_available_or_native_default(self):
        p = request_payload(); del p['max_tokens']
        self.assertEqual(guard_qwen_context(p, 65536, 100, 4096)['max_tokens'], 4096)
        self.assertEqual(guard_qwen_context(p, 65536, 100)['max_tokens'], 65404)


class StubNative(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, data):
        value = json.dumps(data).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(value)))
        self.end_headers()
        try: self.wfile.write(value)
        except (BrokenPipeError, ConnectionResetError): pass

    def do_GET(self):
        self.server.paths.append(self.path)
        if self.path == '/v1/models':
            return self.reply(200, {'data': [{'id': self.server.model}]})
        if self.path == '/props':
            return self.reply(200, {'model_alias': self.server.props_model or self.server.model,
                'default_generation_settings': {'n_ctx': self.server.context, 'params': {'n_predict': -1}}})
        self.reply(404, {})

    def do_POST(self):
        p = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
        self.server.paths.append(self.path)
        if self.path == '/v1/chat/completions/input_tokens':
            self.server.counted = p
            self.server.count_started.set()
            self.server.release_count.wait(3)
            return self.reply(self.server.count_status, {'input_tokens': self.server.count,
                'secret_test_string': 'THIS_MUST_NOT_LEAK'})
        if self.path == '/v1/chat/completions':
            self.server.generated = p
            return self.reply(200, {'id': 'synthetic', 'object': 'chat.completion',
                'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'Synthetic answer'},
                             'finish_reason': 'stop'}], 'usage': {'prompt_tokens': 100, 'completion_tokens': 3}})
        self.reply(404, {})


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.native = ThreadingHTTPServer(('127.0.0.1', 0), StubNative)
        self.native.daemon_threads = True
        self.native.model = 'qwen3.8-27b-q6k'; self.native.props_model = None
        self.native.context = 65536; self.native.count = 60000; self.native.count_status = 200
        self.native.paths = []; self.native.counted = None; self.native.generated = None
        self.native.count_started = threading.Event(); self.native.release_count = threading.Event()
        self.native.release_count.set()
        bridge.UPSTREAM_PORT = self.native.server_port
        self.native_thread = threading.Thread(target=self.native.serve_forever, daemon=True); self.native_thread.start()
        self.proxy = bridge.BridgeServer(('127.0.0.1', 0), bridge.BridgeHandler)
        self.proxy.request_timeout = 10
        self.proxy_thread = threading.Thread(target=self.proxy.serve_forever, daemon=True); self.proxy_thread.start()

    def tearDown(self):
        self.native.release_count.set()
        self.proxy.shutdown(); self.proxy.server_close()
        self.native.shutdown(); self.native.server_close()
        self.proxy_thread.join(); self.native_thread.join()

    def post(self, value):
        req = urllib.request.Request('http://127.0.0.1:%s/v1/chat/completions' % self.proxy.server_port,
            json.dumps(value).encode(), {'Content-Type': 'application/json'}, method='POST')
        try:
            with urllib.request.urlopen(req, timeout=4) as r:return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.load(e)

    def test_entire_normalized_wire_body_is_counted_then_guarded(self):
        p = request_payload(model='server-active', reasoning_effort='low', tools=[{'type': 'function',
            'function': {'name': 'find', 'parameters': {'type': 'object', 'properties': {'q': {'type': 'string'}}}}}])
        p['messages'] = [{'role': 'user', 'content': 'one'}, {'role': 'assistant', 'content': 'two',
            'reasoning': 'synthetic past reasoning', 'tool_calls': [{'id': 'call1', 'type': 'function',
            'function': {'name': 'find', 'arguments': '{"q":"synthetic"}'}}]},
            {'role': 'tool', 'tool_call_id': 'call1', 'content': 'source'}]
        status, response = self.post(p)
        self.assertEqual(status, 200)
        counted, generated = self.native.counted, self.native.generated
        self.assertEqual(counted['model'], 'qwen3.8-27b-q6k')
        self.assertEqual(counted['messages'][1]['reasoning_content'], 'synthetic past reasoning')
        self.assertEqual(counted['messages'], generated['messages'])
        for key in ('tools', 'chat_template_kwargs', 'reasoning_effort', 'temperature', 'top_p'):
            self.assertEqual(counted[key], generated[key])
        self.assertEqual(generated['max_tokens'], 5504)
        self.assertEqual(self.native.paths, ['/v1/models', '/props', '/v1/chat/completions/input_tokens', '/v1/chat/completions'])

    def test_overflow_never_reaches_generation(self):
        self.native.count = 65535
        status, reply = self.post(request_payload())
        self.assertEqual(status, 400)
        self.assertEqual(reply['error']['code'], 'context_length_exceeded')
        self.assertIsNone(self.native.generated)
        self.assertEqual(len(self.proxy.active_requests), 0)

    def test_model_switch_and_failed_count_are_closed_and_sanitized(self):
        self.native.props_model = 'whittle-qwen-3.8-35b-a3b'
        self.assertEqual(self.post(request_payload())[0], 503)
        self.assertIsNone(self.native.counted)
        self.native.props_model = None; self.native.count_status = 500
        status, reply = self.post(request_payload())
        self.assertEqual(status, 503)
        self.assertNotIn('THIS_MUST_NOT_LEAK', json.dumps(reply))
        self.assertIsNone(self.native.generated)

    def test_non_qwen_request_does_not_probe_context(self):
        self.native.model = 'whittle-qwen-3.8-35b-a3b'
        status, reply = self.post(request_payload(model=self.native.model))
        self.assertEqual(status, 200)
        self.assertEqual(self.native.paths, ['/v1/models', '/v1/chat/completions'])

    def test_cancellation_during_count_prevents_generation(self):
        self.native.release_count.clear()
        result = []
        t = threading.Thread(target=lambda: result.append(self.post(request_payload())), daemon=True); t.start()
        self.assertTrue(self.native.count_started.wait(2))
        self.assertEqual(self.proxy.cancel_requests(), 1)
        t.join(2)
        self.assertFalse(t.is_alive())
        self.assertEqual(result[0][0], 422)
        self.assertIsNone(self.native.generated)

    def test_deadline_during_count_prevents_generation(self):
        self.native.release_count.clear(); self.proxy.request_timeout = .15
        status, reply = self.post(request_payload())
        self.assertEqual(status, 504)
        self.assertIsNone(self.native.generated)


if __name__ == '__main__':
    unittest.main(verbosity=2)
