#!/opt/homebrew/bin/python3
import http.client
import hmac
import json
import os
import select
import socket
import threading
import time
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from qwen_reasoning import ChatStream, SSEDecoder, error_payload, is_muse_model, is_medgemma_model, is_obliterated_model, is_ornith_model, is_ornith_max_model, is_laguna_model, is_imperum_model, is_sft_model, is_whittle_model, is_qwen38_original_model, normalize_effort_fields, normalize_request, normalize_response
from qwen_reasoning import QwenContextError, guard_qwen_context

LISTEN_HOST = '127.0.0.1'
LISTEN_PORT = int(os.environ.get('THUNDER_BRIDGE_PORT', '1235'))
UPSTREAM_HOST = os.environ.get('THUNDER_SERVER_HOST', '127.0.0.1')
UPSTREAM_PORT = int(os.environ.get('THUNDER_SERVER_PORT', '1234'))
MAX_REQUEST_BYTES = 64 * 1024 * 1024
HOP_BY_HOP_HEADERS = {
    'connection',
    'keep-alive',
    'proxy-authenticate',
    'proxy-authorization',
    'te',
    'trailer',
    'transfer-encoding',
    'upgrade',
}


def apply_qwen_context_guard(payload, native_json):
    """Use native chat counting after route/template normalization; no inference."""
    if not is_qwen38_original_model(payload.get('model')):
        return payload
    props = native_json('GET', '/props', None)
    if (not isinstance(props, dict)
            or not is_qwen38_original_model(props.get('model_alias'))):
        raise QwenContextError('context_model_changed',
                               'Активная модель изменилась. Повторите запрос после загрузки Qwen.', 503)
    settings = props.get('default_generation_settings')
    if not isinstance(settings, dict):
        raise QwenContextError('context_measurement_unavailable',
                               'Не удалось проверить размер контекста Qwen. Повторите запрос.', 503)
    counted = native_json('POST', '/v1/chat/completions/input_tokens', payload)
    count = counted.get('input_tokens') if isinstance(counted, dict) else None
    params = settings.get('params')
    default_output = params.get('n_predict', -1) if isinstance(params, dict) else -1
    return guard_qwen_context(payload, settings.get('n_ctx'), count, default_output)


def extract_message_text(content):
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ValueError('Unsupported developer/system message content.')

    parts = []
    for item in content:
        if not isinstance(item, dict) or item.get('type') != 'input_text':
            raise ValueError('Unsupported developer/system content item.')
        text = item.get('text')
        if not isinstance(text, str):
            raise ValueError('Developer/system input_text is missing text.')
        if text:
            parts.append(text)
    return '\n\n'.join(parts)


def is_reasoning_reference(item):
    return (
        isinstance(item, dict)
        and item.get('type') == 'item_reference'
        and isinstance(item.get('id'), str)
        and item['id'].startswith('rs_')
    )


def model_route_error(model, active_models):
    medical_active = any(is_medgemma_model(name) for name in active_models)
    auto = str(model or '').rsplit('/', 1)[-1].strip().lower() in {
        'server-active', 'qwen-bonsai-auto', 'active gpu model'}
    qwen38_original_active = any(is_qwen38_original_model(name) for name in active_models)
    if is_qwen38_original_model(model) and not qwen38_original_active:
        return {'type': 'model_not_active', 'code': 'qwen38_original_not_active',
                'message': 'Original Qwen3.8-27B is not active. Select it in the server panel.'}
    if qwen38_original_active and not (is_qwen38_original_model(model) or auto):
        return {'type': 'model_not_active', 'code': 'qwen38_original_requires_fixed_model',
                'message': 'Original Qwen3.8-27B is active. Select it or the active server model.'}
    whittle_active = any(is_whittle_model(name) for name in active_models)
    if is_whittle_model(model) and not whittle_active:
        return {'type': 'model_not_active', 'code': 'whittle_not_active',
                'message': 'Whittle is not active. Select it in the server panel.'}
    if whittle_active and not (is_whittle_model(model) or auto):
        return {'type': 'model_not_active', 'code': 'whittle_requires_fixed_model',
                'message': 'Whittle is active. Select Whittle or the active server model.'}
    sft_active = any(is_sft_model(name) for name in active_models)
    if is_sft_model(model) and not sft_active:
        return {'type': 'model_not_active', 'code': 'sft_not_active',
                'message': 'SFT Lab is not active. Select it in the server panel.'}
    if sft_active and not (is_sft_model(model) or auto):
        return {'type': 'model_not_active', 'code': 'sft_requires_fixed_model',
                'message': 'SFT Lab is active. Select SFT Teacher Nemotron 14B or the active server model.'}
    imperum_active = any(is_imperum_model(name) for name in active_models)
    if is_imperum_model(model) and not imperum_active:
        return {'type': 'model_not_active', 'code': 'imperum_not_active',
                'message': 'Imperum CybersecurityLLM v1.0 is not active. Select it in the server panel.'}
    if imperum_active and not (is_imperum_model(model) or auto):
        return {'type': 'model_not_active', 'code': 'imperum_requires_fixed_model',
                'message': 'Imperum CybersecurityLLM v1.0 is active. Select it or the active server model.'}
    laguna_active = any(is_laguna_model(name) for name in active_models)
    if is_laguna_model(model) and not laguna_active:
        return {'type': 'model_not_active', 'code': 'laguna_not_active',
                'message': 'Laguna XS 2.1 is not active. Select it in the server panel.'}
    if laguna_active and not (is_laguna_model(model) or auto):
        return {'type': 'model_not_active', 'code': 'laguna_requires_fixed_model',
                'message': 'Laguna XS 2.1 is active. Select it or the active server model.'}
    max_active = any(is_ornith_max_model(name) for name in active_models)
    if is_ornith_max_model(model) and not max_active:
        return {'type': 'model_not_active', 'code': 'ornith_max_not_active',
                'message': 'Ornith 1.5 MAX is not active. Select it in the server panel.'}
    if max_active and not (is_ornith_max_model(model) or auto):
        return {'type': 'model_not_active', 'code': 'ornith_max_requires_fixed_model',
                'message': 'Ornith 1.5 MAX is active. Select MAX or the active server model.'}
    ornith_active = any(is_ornith_model(name) for name in active_models)
    if is_ornith_model(model) and not ornith_active:
        return {'type': 'model_not_active', 'code': 'ornith_not_active',
                'message': 'Ornith is not active. Select Ornith in the server panel.'}
    if ornith_active and not (is_ornith_model(model) or auto):
        return {'type': 'model_not_active', 'code': 'ornith_requires_fixed_model',
                'message': 'Ornith is active. Select Ornith or the active server model.'}
    obliterated_active = any(is_obliterated_model(name) for name in active_models)
    if is_obliterated_model(model) and not obliterated_active:
        return {'type': 'model_not_active', 'code': 'obliterated_not_active',
                'message': 'Qwen OBLITERATED is not active. Select Qwen OBLITERATED in the server panel.'}
    if obliterated_active and not (is_obliterated_model(model) or auto):
        return {'type': 'model_not_active', 'code': 'obliterated_requires_fixed_model',
                'message': 'Qwen OBLITERATED is active. Select Qwen OBLITERATED or the active server model.'}
    if is_medgemma_model(model) and not medical_active:
        return {'type': 'model_not_active', 'code': 'medgemma_not_active',
                'message': 'MedGemma is not active. Select MedGemma in the server panel.'}
    if medical_active and not (is_medgemma_model(model) or auto):
        return {'type': 'model_not_active', 'code': 'medgemma_requires_fixed_model',
                'message': 'MedGemma is active. Select MedGemma or the active server model.'}
    muse_active = any(is_muse_model(name) for name in active_models)
    if is_muse_model(model) and not muse_active:
        return {'type': 'model_not_active', 'code': 'muse_not_active',
                'message': 'Muse Glimmer 30B is not active. Select Muse in the server panel.'}
    if muse_active and not is_muse_model(model):
        return {'type': 'model_not_active', 'code': 'muse_requires_fixed_model',
                'message': 'Muse Glimmer uses a separate 128K model entry. Select Muse Glimmer 30B explicitly.'}
    return None


def normalize_responses_tool_images(input_items):
    """Keep tool replies textual and relay their images to llama.cpp's vision input.

    llama.cpp accepts input_image in user messages, but not in Responses
    function_call_output. Flush images after consecutive tool replies so parallel
    calls all receive their outputs before the supplemental user message.
    """
    normalized = []
    pending_images = []
    tool_sources = {}
    for item in input_items:
        if isinstance(item, dict) and item.get('type') == 'function_call':
            source = str(item.get('name') or 'tool')
            try:
                arguments = json.loads(item.get('arguments') or '{}')
            except (ValueError, TypeError):
                arguments = None
            if isinstance(arguments, dict):
                for key in ('file_path', 'path', 'url'):
                    if isinstance(arguments.get(key), str):
                        source += f' ({key}={json.dumps(arguments[key], ensure_ascii=False)})'
                        break
            tool_sources[item.get('call_id')] = source
        is_tool_output = isinstance(item, dict) and item.get('type') == 'function_call_output'
        if pending_images and not is_tool_output:
            normalized.append({'type': 'message', 'role': 'user', 'content': pending_images})
            pending_images = []
        output = item.get('output') if is_tool_output else None
        if isinstance(output, list) and any(
            isinstance(part, dict) and part.get('type') == 'input_image' for part in output
        ):
            text_output = []
            image_number = 0
            for part in output:
                if isinstance(part, dict) and part.get('type') == 'input_image':
                    image_number += 1
                    label = f"Image {image_number} from tool call {item.get('call_id', '')}"
                    source = tool_sources.get(item.get('call_id'))
                    if source:
                        label += f' — {source}'
                    text_output.append({'type': 'input_text', 'text': f'[{label} is attached below.]'})
                    pending_images.extend([{'type': 'input_text', 'text': label + ':'}, part])
                else:
                    text_output.append(part)
            item = {**item, 'output': text_output}
        normalized.append(item)
    if pending_images:
        normalized.append({'type': 'message', 'role': 'user', 'content': pending_images})
    return normalized


def normalize_responses_payload(body):
    payload = json.loads(body.decode('utf-8'))
    if not isinstance(payload, dict):
        return body

    normalize_effort_fields(payload)
    input_items = payload.get('input')
    if not isinstance(input_items, list):
        return json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode('utf-8')

    system_parts = []
    instructions = payload.get('instructions')
    if isinstance(instructions, str) and instructions:
        system_parts.append(instructions)

    normalized_input = []
    for item in input_items:
        if (
            isinstance(item, dict)
            and item.get('type') in {None, 'message'}
            and item.get('role') in {'developer', 'system'}
        ):
            text = extract_message_text(item.get('content'))
            if text:
                system_parts.append(text)
            continue
        if is_reasoning_reference(item):
            continue
        normalized_input.append(item)

    payload['instructions'] = '\n\n'.join(system_parts) if system_parts else None
    payload['input'] = normalize_responses_tool_images(normalized_input)
    return json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode('utf-8')


class BridgeHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, format_string, *args):
        return

    def do_GET(self):
        parsed = urlsplit(self.path)
        if parsed.path.startswith('/v1/reasoning/status/'):
            request_id = parsed.path.rsplit('/', 1)[-1]
            with self.server.status_lock:
                status = self.server.statuses.get(request_id)
            self.send_json(200 if status else 404, status or {'error': {'message': 'Unknown request id'}})
            return
        if parsed.path == '/v1/models' and 'client_version' in parse_qs(parsed.query):
            self.send_json(200, {'models': []})
            return
        self.proxy_request()

    def do_POST(self):
        if urlsplit(self.path).path == '/internal/cancel':
            token = self.server.control_token
            if (not token or self.headers.get('Origin') or
                    not hmac.compare_digest(self.headers.get('Authorization', '').encode(), ('Bearer ' + token).encode())):
                self.send_json(403, {'error': {'message': 'Forbidden'}})
                return
            self.send_json(200, {'cancelled': self.server.cancel_requests()})
            return
        self.proxy_request()

    def send_json(self, status, payload):
        body = json.dumps(payload, separators=(',', ':')).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Connection', 'close')
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def check_model_route(self, model):
        # Resolve every generation request: llama-server can accept arbitrary
        # model names, and a TTL cache could route another model's request into
        # Muse immediately after the server panel switched models.
        connection = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=5)
        try:
            headers = {'Accept': 'application/json'}
            if self.headers.get('Authorization'):
                headers['Authorization'] = self.headers['Authorization']
            connection.request('GET', '/v1/models', headers=headers)
            response = connection.getresponse()
            if response.status != 200:
                raise ValueError('Model catalog unavailable')
            catalog = json.loads(response.read(1024 * 1024))
            rows = catalog.get('data')
            if not isinstance(rows, list):
                raise ValueError('Invalid model catalog')
            error = model_route_error(model, [row.get('id') for row in rows if isinstance(row, dict)])
            if error:
                self.send_json(503, {'error': error})
                return False
            self.medical_route = any(is_medgemma_model(row.get('id')) for row in rows if isinstance(row, dict))
            self.whittle_route = any(is_whittle_model(row.get('id')) for row in rows if isinstance(row, dict))
            self.qwen38_original_route = next((row['id'] for row in rows if isinstance(row, dict)
                                              and is_qwen38_original_model(row.get('id'))), None)
            self.sft_route = any(is_sft_model(row.get('id')) for row in rows if isinstance(row, dict))
            self.imperum_route = any(is_imperum_model(row.get('id')) for row in rows if isinstance(row, dict))
            self.laguna_route = any(is_laguna_model(row.get('id')) for row in rows if isinstance(row, dict))
            self.ornith_max_route = any(is_ornith_max_model(row.get('id')) for row in rows if isinstance(row, dict))
            self.ornith_route = any(is_ornith_model(row.get('id')) for row in rows if isinstance(row, dict))
            # NInfer requires the exact advertised model ID. Resolve only the
            # established Bonsai/Auto aliases after checking the live catalog.
            requested = str(model or '').rsplit('/', 1)[-1].strip().lower()
            self.bonsai_route = any(row.get('id') == 'bonsai-2-27b' for row in rows if isinstance(row, dict)) and requested in {
                'bonsai-2-27b', 'bonsai 2 27b', 'server-active', 'qwen-bonsai-auto', 'active gpu model'}
            return True
        except (OSError, http.client.HTTPException, ValueError, TypeError, AttributeError):
            self.send_json(503, {'error': {'type': 'model_not_active', 'code': 'model_catalog_unavailable',
                                        'message': 'The active GPU model could not be verified. Retry after the model finishes loading.'}})
            return False
        finally:
            connection.close()

    def proxy_request(self):
        try:
            content_length = int(self.headers.get('Content-Length', '0'))
        except ValueError:
            self.send_json(400, {'error': {'message': 'Invalid Content-Length.'}})
            return

        if content_length < 0:
            self.send_json(400, {'error': {'message': 'Invalid Content-Length.'}})
            return

        if content_length > MAX_REQUEST_BYTES:
            self.send_json(413, {'error': {'message': 'Request body is too large.'}})
            return

        body = self.rfile.read(content_length) if content_length else None
        original_body = body
        is_chat = self.command == 'POST' and urlsplit(self.path).path == '/v1/chat/completions'
        if is_chat:
            try:
                original = json.loads(body or b'{}')
                supplied_thinking = 'enable_thinking' in (original.get('chat_template_kwargs') or {})
                payload = normalize_request(original)
                body = json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode()
            except (ValueError, TypeError, AttributeError) as error:
                self.send_json(400, {'error': {'message': str(error), 'type': 'invalid_request_error'}})
                return
        if self.command == 'POST' and urlsplit(self.path).path == '/v1/responses' and body:
            try:
                body = normalize_responses_payload(body)
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
                self.send_json(400, {'error': {'message': f'Invalid Responses JSON: {error}'}})
                return

        if is_chat or (self.command == 'POST' and urlsplit(self.path).path == '/v1/responses'):
            payload = json.loads(body or b'{}')
            if isinstance(payload, dict) and not self.check_model_route(payload.get('model')):
                return
            if getattr(self, 'qwen38_original_route', None):
                # Resolve Auto before interpreting the effort; the generic route
                # has legacy high/xhigh aliases that do not apply to original Qwen.
                payload = json.loads(original_body or b'{}')
                payload['model'] = self.qwen38_original_route
                try:
                    payload = normalize_request(payload) if is_chat else json.loads(
                        normalize_responses_payload(json.dumps(payload).encode()))
                except (ValueError, TypeError) as error:
                    self.send_json(400, {'error': {'message': str(error), 'type': 'invalid_request_error'}})
                    return
                thinking = payload.get('chat_template_kwargs', {}).get('enable_thinking', True)
                payload.setdefault('temperature', 1.0 if thinking else 0.7)
                payload.setdefault('top_p', 0.95 if thinking else 0.8)
                payload.setdefault('top_k', 20)
                payload.setdefault('min_p', 0.0)
                payload.setdefault('presence_penalty', 0.0 if thinking else 1.5)
                payload.setdefault('repeat_penalty', 1.0)
                body = json.dumps(payload, ensure_ascii=False).encode()
            elif getattr(self, 'whittle_route', False):
                payload['model'] = 'whittle-qwen-3.8-35b-a3b'
                payload.setdefault('temperature', 0.7)
                payload.setdefault('top_p', 0.8)
                payload.setdefault('top_k', 20)
                payload.setdefault('repeat_penalty', 1.05)
                # Restore Auto requests before legacy model aliases can turn
                # high into xhigh; an explicit template tier also survives Bifrost.
                original_payload = json.loads(original_body or b'{}')
                original_reasoning = original_payload.get('reasoning')
                original_kwargs = original_payload.get('chat_template_kwargs') or {}
                effort = original_payload.get('reasoning_effort',
                    original_reasoning.get('effort') if isinstance(original_reasoning, dict) else None)
                if isinstance(original_kwargs, dict):
                    effort = original_kwargs.get('reasoning_effort', effort)
                if effort is not None:
                    payload['reasoning_effort'] = effort
                    payload.setdefault('chat_template_kwargs', {})['reasoning_effort'] = effort
                try:
                    normalize_effort_fields(payload)
                except (ValueError, TypeError) as error:
                    self.send_json(400, {'error': {'message': str(error), 'type': 'invalid_request_error'}})
                    return
                body = json.dumps(payload, ensure_ascii=False).encode()
            elif getattr(self, 'sft_route', False):
                payload['model'] = 'sft-nemotron-14b'
                payload = normalize_request(payload)
                body = json.dumps(payload, ensure_ascii=False).encode()
            elif getattr(self, 'imperum_route', False):
                payload['model'] = 'imperum-cybersecurityllm-v1.0'
                payload.setdefault('temperature', 0.3)
                if is_chat and not supplied_thinking:
                    payload['chat_template_kwargs']['enable_thinking'] = False
                normalize_effort_fields(payload)
                body = json.dumps(payload, ensure_ascii=False).encode()
            elif getattr(self, 'laguna_route', False):
                payload['model'] = 'laguna-xs-2.1'
                normalize_effort_fields(payload)
                body = json.dumps(payload, ensure_ascii=False).encode()
            elif getattr(self, 'ornith_route', False):
                payload['model'] = 'ornith-1.5-max' if getattr(self, 'ornith_max_route', False) else 'ornith-1.5-35b-a3b'
                # Auto-model requests were normalized before their backend was
                # known. Restore the original tier instead of Bonsai's aliases.
                original_payload = json.loads(original_body or b'{}')
                original_reasoning = original_payload.get('reasoning')
                original_kwargs = original_payload.get('chat_template_kwargs')
                effort = original_payload.get('reasoning_effort',
                    original_reasoning.get('effort') if isinstance(original_reasoning, dict)
                    else original_kwargs.get('reasoning_effort') if isinstance(original_kwargs, dict) else None)
                if effort is not None:
                    payload['reasoning_effort'] = effort
                    payload.setdefault('chat_template_kwargs', {})['reasoning_effort'] = effort
                normalize_effort_fields(payload)
                body = json.dumps(payload, ensure_ascii=False).encode()
            elif getattr(self, 'medical_route', False):
                payload['model'] = 'medgemma-27b-q6k'
                body = json.dumps(payload, ensure_ascii=False).encode()
            elif getattr(self, 'bonsai_route', False):
                payload['model'] = 'bonsai-2-27b'
                body = json.dumps(payload, ensure_ascii=False).encode()

        upstream_headers = {}
        for name in ('Content-Type', 'Authorization', 'Accept', 'User-Agent'):
            value = self.headers.get(name)
            if value:
                upstream_headers[name] = value

        if is_chat:
            self.proxy_chat(body)
            return

        connection = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=900)
        active = self.server.register_request() if self.command == 'POST' and urlsplit(self.path).path in ('/v1/responses', '/responses', '/v1/completions', '/completion', '/v1/messages') else None
        response_started = False
        try:
            if active is not None:
                self.server.connect_request(active, connection)
            connection.request(self.command, self.path, body=body, headers=upstream_headers)
            upstream = connection.getresponse()

            self.send_response(upstream.status, upstream.reason)
            for name, value in upstream.getheaders():
                lowered = name.lower()
                if lowered in HOP_BY_HOP_HEADERS or lowered == 'content-length':
                    continue
                self.send_header(name, value)
            self.send_header('Connection', 'close')
            self.end_headers()
            response_started = True

            while True:
                chunk = upstream.read1(64 * 1024)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (ConnectionError, TimeoutError, OSError, http.client.HTTPException) as error:
            if not response_started and not self.wfile.closed:
                try:
                    if active is not None and active['cancelled']:
                        self.send_json(422, {'error': {'message': 'Generation cancelled from the server panel.', 'code': 'cancelled'}})
                    else:
                        self.send_json(502, {'error': {'message': f'Upstream is unavailable: {error}'}})
                except (BrokenPipeError, ConnectionResetError):
                    pass
        finally:
            if active is not None:
                self.server.unregister_request(active)
            connection.close()
            self.close_connection = True

    def proxy_chat(self, body):
        request_id = self.headers.get('X-Request-ID') or str(uuid.uuid4())
        if len(request_id) > 128 or not all(c.isalnum() or c in '-_.' for c in request_id):
            self.send_json(400, {'error': {'message': 'Invalid X-Request-ID'}})
            return
        stopped = threading.Event()
        interruption = []
        upstream_socket = []
        started = False
        stream = ChatStream()
        status = None
        completion_id = None
        upstream = None
        deadline = time.monotonic() + self.server.request_timeout
        connection = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=self.server.idle_timeout)
        active = self.server.register_request()
        headers = {name: self.headers[name] for name in ('Content-Type', 'Authorization', 'Accept', 'User-Agent') if self.headers.get(name)}

        def remember(value):
            # Bounded status metadata only. Never store deltas, reasoning, or messages.
            with self.server.status_lock:
                record = {'request_id': request_id, **value}
                if completion_id:
                    record['completion_id'] = completion_id
                for key in [request_id] + ([completion_id] if completion_id else []):
                    self.server.statuses[key] = record
                    self.server.statuses.move_to_end(key)
                while len(self.server.statuses) > 256:
                    self.server.statuses.popitem(last=False)

        def watch():
            while not stopped.wait(.05):
                cause = 'cancelled' if active['cancelled'] else None
                if time.monotonic() >= deadline:
                    cause = 'timeout'
                elif not cause:
                    try:
                        readable, _, _ = select.select([self.connection], [], [], 0)
                        if readable and not self.connection.recv(1, socket.MSG_PEEK):
                            cause = 'cancelled'
                    except OSError:
                        cause = 'cancelled'
                if cause:
                    interruption.append(cause)
                    if upstream_socket:
                        try:
                            upstream_socket[0].shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
                    return

        def write(chunks):
            try:
                for chunk in chunks:
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                if not interruption:
                    interruption.append('cancelled')
                raise

        remember({'status': 'in_progress'})
        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            payload = json.loads(body)
            if is_qwen38_original_model(payload.get('model')):
                def native_json(method, path, value):
                    if active['cancelled'] or interruption:
                        raise ConnectionAbortedError('cancelled')
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError('context preflight timeout')
                    # CPU-only routes do not enqueue a generation. Each call is
                    # cancellable through the same registered request/socket.
                    probe = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT,
                                                       timeout=min(15, remaining))
                    try:
                        self.server.connect_request(active, probe)
                        upstream_socket[:] = [probe.sock]
                        probe_headers = dict(headers)
                        probe_headers['Content-Type'] = 'application/json'
                        probe_headers['Accept'] = 'application/json'
                        encoded = None if value is None else json.dumps(value, ensure_ascii=False).encode()
                        probe.request(method, path, body=encoded, headers=probe_headers)
                        response = probe.getresponse()
                        if response.status != 200:
                            raise QwenContextError('context_measurement_unavailable',
                                                   'Не удалось точно измерить контекст Qwen. '
                                                   'Проверьте формат запроса и повторите.',
                                                   400 if response.status == 400 else 503)
                        data = response.read(MAX_REQUEST_BYTES + 1)
                        if len(data) > MAX_REQUEST_BYTES:
                            raise QwenContextError('context_measurement_unavailable',
                                                   'Ответ подсчёта контекста Qwen слишком велик.', 503)
                        try:
                            return json.loads(data)
                        except (ValueError, UnicodeDecodeError):
                            raise QwenContextError('context_measurement_unavailable',
                                                   'Сервис Qwen вернул неверный результат подсчёта контекста.', 503) from None
                    finally:
                        upstream_socket.clear()
                        with self.server.active_lock:
                            active['socket'] = None
                        probe.close()
                payload = apply_qwen_context_guard(payload, native_json)
                body = json.dumps(payload, ensure_ascii=False).encode()
                if active['cancelled'] or interruption:
                    raise ConnectionAbortedError('cancelled')
            self.server.connect_request(active, connection)
            upstream_socket.append(connection.sock)
            connection.request('POST', self.path, body=body, headers=headers)
            upstream = connection.getresponse()
            if upstream.status >= 400:
                data = upstream.read()
                self.send_json(upstream.status, json.loads(data))
                status = {'status': 'failed', 'cause': 'upstream_error'}
                return
            if 'text/event-stream' not in upstream.getheader('Content-Type', ''):
                response, status = normalize_response(json.loads(upstream.read()))
                self.send_json(200 if status['status'] == 'completed' else 422, response)
                return
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('X-Request-ID', request_id)
            self.send_header('Connection', 'close')
            self.end_headers()
            started = True
            decoder = SSEDecoder()
            while not stream.terminal:
                chunk = upstream.read1(64 * 1024)
                if not chunk:
                    write(stream.abort('cancelled' if active['cancelled'] else interruption[0] if interruption else 'upstream_disconnect'))
                    break
                for data in decoder.feed(chunk):
                    if data == '[DONE]':
                        write(stream.done())
                    else:
                        obj = json.loads(data)
                        if (not completion_id and isinstance(obj.get('id'), str)
                                and len(obj['id']) <= 128
                                and all(c.isalnum() or c in '-_.' for c in obj['id'])):
                            completion_id = obj['id']
                            remember({'status': 'in_progress'})
                        write(stream.process(obj))
                    if stream.terminal:
                        break
            status = stream.status
        except QwenContextError as error:
            status = {'status': 'failed', 'cause': error.code}
            try:
                self.send_json(error.status, {'error': {
                    'type': 'invalid_request_error' if error.status == 400 else 'context_measurement_error',
                    'code': error.code, 'message': str(error)}})
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
        except (ConnectionError, TimeoutError, OSError, http.client.HTTPException, ValueError, TypeError, AttributeError) as error:
            cause = 'cancelled' if active['cancelled'] else interruption[0] if interruption else ('timeout' if isinstance(error, TimeoutError) else 'upstream_disconnect')
            chunks = stream.abort(cause)
            status = stream.status
            try:
                if started:
                    write(chunks)
                else:
                    # 409 is retried by common OpenAI clients; cancellation is terminal.
                    self.send_json(422 if cause == 'cancelled' else 504 if cause == 'timeout' else 502, error_payload(status))
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
        finally:
            self.server.unregister_request(active)
            stopped.set()
            if upstream is not None:
                upstream.close()
            connection.close()
            if upstream_socket:
                try:
                    upstream_socket[0].close()
                except OSError:
                    pass
            watcher.join(timeout=.2)
            remember(status or stream.status or {'status': 'failed', 'cause': 'upstream_error'})
            self.close_connection = True


class BridgeServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    # End inside Bifrost's 1800 s request / 600 s idle deadlines so the gateway
    # can forward a structured terminal error while the client is connected.
    request_timeout = 7200
    idle_timeout = 540

    def __init__(self, *args, **kwargs):
        self.control_token = kwargs.pop('control_token', '')
        super().__init__(*args, **kwargs)
        self.status_lock = threading.Lock()
        self.statuses = OrderedDict()
        self.active_lock = threading.Lock()
        self.active_requests = {}

    def register_request(self):
        active = {'id': uuid.uuid4().hex, 'socket': None, 'cancelled': False}
        with self.active_lock:
            self.active_requests[active['id']] = active
        return active

    def connect_request(self, active, connection):
        connection.connect()
        with self.active_lock:
            if active['cancelled']:
                connection.close()
                raise ConnectionAbortedError('cancelled')
            active['socket'] = connection.sock

    def unregister_request(self, active):
        # Remove before closing, so cancellation cannot touch a reused descriptor.
        with self.active_lock:
            self.active_requests.pop(active['id'], None)

    def cancel_requests(self):
        with self.active_lock:
            active = [value for value in self.active_requests.values() if not value['cancelled']]
            for value in active:
                value['cancelled'] = True
                if value['socket'] is not None:
                    try:
                        value['socket'].shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
            return len(active)


if __name__ == '__main__':
    token = os.environ.get('THUNDER_BRIDGE_CONTROL_TOKEN', '')
    BridgeServer((LISTEN_HOST, LISTEN_PORT), BridgeHandler, control_token=token).serve_forever()
