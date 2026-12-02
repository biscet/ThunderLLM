import importlib.util
import io
import json
import os
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from qwen_reasoning import is_qwen38_original_model, normalize_request

spec = importlib.util.spec_from_file_location('bridge', HERE / 'bridge.py')
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)


def fail(message):
    raise ValueError(message)


class OriginalQwenTests(unittest.TestCase):
    def payload(self, effort=None, **extra):
        value = {'model': 'qwen3.8-27b-q6k', 'messages': [{'role': 'user', 'content': 'Привет'}], **extra}
        if effort is not None:
            value['reasoning_effort'] = effort
        return value

    def test_exact_aliases_only(self):
        for name in ('qwen3.8-27b', 'qwen3.8-27b-q6k', 'provider/Qwen3.8-27B-Q6K'):
            self.assertTrue(is_qwen38_original_model(name))
        for name in ('Whittle Qwen 3.8 35B-A3B', 'qwen3.8-27b-obliterated-v3-q5km', 'qwen3.8-27b-other'):
            self.assertFalse(is_qwen38_original_model(name))

    def test_native_tiers_without_invented_budgets(self):
        for effort in ('low', 'medium', 'xhigh'):
            with self.subTest(effort=effort):
                before = self.payload(effort)
                result = normalize_request(before)
                self.assertEqual(result['reasoning_effort'], effort)
                self.assertEqual(result['chat_template_kwargs'], {
                    'enable_thinking': True, 'preserve_thinking': True, 'reasoning_effort': effort})
                self.assertNotIn('reasoning_budget_tokens', result)
                self.assertNotIn('chat_template_kwargs', before)

    def test_template_field_survives_a_gateway_lowering_xhigh(self):
        result = normalize_request(self.payload('high', chat_template_kwargs={'reasoning_effort': 'xhigh'}))
        self.assertEqual(result['reasoning_effort'], 'xhigh')

    def test_none_and_off_use_template_switch(self):
        for effort in ('none', 'off'):
            result = normalize_request(self.payload(effort))
            self.assertFalse(result['chat_template_kwargs']['enable_thinking'])
            self.assertNotIn('reasoning_effort', result)
            self.assertNotIn('reasoning_effort', result['chat_template_kwargs'])

    def test_unset_uses_native_default_and_preserves_explicit_switch(self):
        for effort in (None, ''):
            result = normalize_request(self.payload(effort))
            self.assertTrue(result['chat_template_kwargs']['enable_thinking'])
            self.assertNotIn('reasoning_budget_tokens', result)
        result = normalize_request(self.payload(chat_template_kwargs={'enable_thinking': False}))
        self.assertFalse(result['chat_template_kwargs']['enable_thinking'])

    def test_invalid_tiers_fail_instead_of_silent_mapping(self):
        for effort in ('high', 'max', 'minimal', 8192):
            with self.subTest(effort=effort), self.assertRaisesRegex(ValueError, 'low, medium or xhigh'):
                normalize_request(self.payload(effort))

    def test_responses_native_tiers_and_disable(self):
        for effort in ('low', 'medium', 'xhigh', 'none'):
            source = {'model': 'qwen3.8-27b-q6k', 'input': 'Привет', 'reasoning': {'effort': effort}}
            result = json.loads(bridge.normalize_responses_payload(json.dumps(source).encode()))
            self.assertEqual(result['chat_template_kwargs']['enable_thinking'], effort != 'none')
            self.assertEqual(result['chat_template_kwargs'].get('reasoning_effort'), None if effort == 'none' else effort)

    def test_existing_whittle_and_obliterated_semantics_unchanged(self):
        whittle = normalize_request(self.payload('high', model='whittle-qwen-3.8-35b-a3b'))
        self.assertEqual(whittle['reasoning_budget_tokens'], 8192)
        obliterated = normalize_request(self.payload('high', model='qwen3.8-27b-obliterated-v3-q5km'))
        self.assertTrue(obliterated['chat_template_kwargs']['enable_thinking'])
        self.assertNotIn('reasoning_budget_tokens', obliterated)

    def test_original_route_admission(self):
        original = ['qwen3.8-27b-q6k']
        for name in ('qwen3.8-27b', 'qwen3.8-27b-q6k', 'server-active'):
            self.assertIsNone(bridge.model_route_error(name, original))
        self.assertEqual(bridge.model_route_error('whittle-qwen-3.8-35b-a3b', original)['code'],
                         'qwen38_original_requires_fixed_model')
        self.assertEqual(bridge.model_route_error('qwen3.8-27b', ['whittle-qwen-3.8-35b-a3b'])['code'],
                         'qwen38_original_not_active')
        self.assertEqual(bridge.model_route_error('qwen3.8-27b', ['qwen3.8-27b-obliterated-v3-q5km'])['code'],
                         'qwen38_original_not_active')

    def invoke_chat(self, payload):
        handler = object.__new__(bridge.BridgeHandler)
        body = json.dumps(payload).encode()
        handler.command = 'POST'
        handler.path = '/v1/chat/completions'
        handler.headers = {'Content-Length': str(len(body))}
        handler.rfile = io.BytesIO(body)
        handler.qwen38_original_route = 'qwen3.8-27b-q6k'
        handler.check_model_route = lambda model: True
        replies = []
        handler.send_json = lambda status, reply: replies.append((status, reply))
        handler.proxy_chat = lambda value: replies.append(('upstream', json.loads(value)))
        handler.proxy_request()
        return replies

    def test_auto_resolves_before_native_interpretation(self):
        replies = self.invoke_chat(self.payload('low', model='server-active'))
        status, result = replies[0]
        self.assertEqual(status, 'upstream')
        self.assertEqual(result['model'], 'qwen3.8-27b-q6k')
        self.assertEqual(result['chat_template_kwargs']['reasoning_effort'], 'low')
        self.assertEqual(result['temperature'], 1.0)
        self.assertEqual(result['top_p'], 0.95)
        self.assertEqual(result['top_k'], 20)
        self.assertEqual(result['repeat_penalty'], 1.0)

    def test_auto_cannot_silently_convert_high_to_xhigh(self):
        replies = self.invoke_chat(self.payload('high', model='server-active'))
        self.assertEqual(replies[0][0], 400)

    def test_explicit_sampling_survives_defaults(self):
        replies = self.invoke_chat(self.payload('medium', temperature=0.4, top_p=0.75, top_k=40))
        result = replies[0][1]
        self.assertEqual((result['temperature'], result['top_p'], result['top_k']), (0.4, 0.75, 40))

    def test_nonthinking_uses_official_default_sampling(self):
        result = self.invoke_chat(self.payload('none'))[0][1]
        self.assertEqual((result['temperature'], result['top_p'], result['presence_penalty']), (0.7, 0.8, 1.5))

    @unittest.skipUnless(os.environ.get('QWEN_CHAT_TEMPLATE'), 'optional official template fixture')
    def test_exact_official_template_accepts_each_supported_option(self):
        from jinja2.sandbox import SandboxedEnvironment
        from jinja2 import nodes
        from jinja2.ext import Extension

        class GenerationExtension(Extension):
            """HF's generation tag marks training spans; it does not change rendered text."""
            tags = {'generation'}

            def parse(self, parser):
                lineno = next(parser.stream).lineno
                body = parser.parse_statements(['name:endgeneration'], drop_needle=True)
                return nodes.CallBlock(self.call_method('_render'), [], [], body).set_lineno(lineno)

            def _render(self, caller):
                return caller()

        env = SandboxedEnvironment(extensions=[GenerationExtension])
        env.globals['raise_exception'] = fail
        template = env.from_string(pathlib.Path(os.environ['QWEN_CHAT_TEMPLATE']).read_text())
        prompts = {}
        for effort in ('low', 'medium', 'xhigh', 'none', ''):
            result = normalize_request(self.payload(effort))
            prompt = template.render(messages=result['messages'], add_generation_prompt=True,
                                     **result['chat_template_kwargs'])
            prompts[effort] = prompt
        self.assertIn('Reasoning effort is set to low.', prompts['low'])
        self.assertIn('Reasoning effort is set to xhigh.', prompts['xhigh'])
        self.assertIn('Reasoning effort is set to xhigh.', prompts[''])
        self.assertNotIn('Reasoning effort is set to', prompts['medium'])
        self.assertTrue(prompts['none'].endswith('<think>\n\n</think>\n\n'))


if __name__ == '__main__':
    unittest.main()
