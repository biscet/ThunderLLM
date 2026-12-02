"""Qwen wire normalization. No conversations or reasoning text are persisted here."""
import copy
import json


def is_whittle_model(model):
    return str(model or '').rsplit('/', 1)[-1].strip().lower() in {
        'whittle-qwen-3.8-35b-a3b', 'whittle qwen 3.8 35b-a3b'}


def is_qwen38_original_model(model):
    return str(model or '').rsplit('/', 1)[-1].strip().lower() in {
        'qwen3.8-27b', 'qwen3.8-27b-q6k'}


class QwenContextError(ValueError):
    """Safe public error: never includes prompts, tool arguments, or upstream bodies."""

    def __init__(self, code, message, status=400):
        super().__init__(message)
        self.code = code
        self.status = status


def guard_qwen_context(payload, context_tokens, prompt_tokens, default_output=-1):
    """Bound output using the loaded model's exact formatted input count.

    The native effort/template and sampling remain independent of this safety
    ceiling. No messages are removed. Counts include replayed thinking and tools.
    """
    if not is_qwen38_original_model(payload.get('model')):
        return payload
    if (type(context_tokens) is not int or context_tokens <= 0
            or type(prompt_tokens) is not int or prompt_tokens <= 0):
        raise QwenContextError('context_measurement_unavailable',
                               'Не удалось точно измерить контекст Qwen. Повторите запрос.', 503)
    output_limits = []
    for field in ('max_tokens', 'max_completion_tokens', 'n_predict'):
        if field not in payload:
            continue
        value = payload[field]
        if type(value) is not int or value == 0 or value < -1:
            raise QwenContextError('invalid_output_budget',
                                   'Лимит ответа Qwen должен быть положительным целым числом или -1.')
        if value > 0:
            output_limits.append(value)
    if not output_limits and type(default_output) is int and default_output > 0:
        output_limits.append(default_output)
    # Native no-context-shift stops one token before n_ctx; leave extra space
    # for speculative verification and any terminal token accounting.
    available = context_tokens - prompt_tokens - 32
    thinking = payload.get('chat_template_kwargs', {}).get('enable_thinking', True) is not False
    minimum = 32 if thinking else 1
    if available < minimum:
        raise QwenContextError('context_length_exceeded',
                               'Контекст Qwen заполнен: не осталось места для ответа. '
                               'Сократите историю или начните новый чат. Сообщения не удалялись.')
    output_tokens = min([available] + output_limits)
    if output_tokens < minimum:
        raise QwenContextError('insufficient_output_budget',
                               'Для ответа с рассуждением Qwen нужно хотя бы 32 выходных токена. '
                               'Увеличьте лимит ответа или выключите рассуждение.')
    result = dict(payload)
    result['max_tokens'] = output_tokens
    # llama.cpp accepts all three aliases; n_predict can override max_tokens.
    for field in ('max_completion_tokens', 'n_predict'):
        if field in result:
            result[field] = output_tokens
    if thinking:
        # Reserve up to 2048 visible tokens and 16 for the thinking end marker.
        # Smaller requests retain an appropriate share for their short answer.
        final_reserve = min(2048, max(16, output_tokens // 4))
        budget = max(0, output_tokens - final_reserve - 16)
        for field in ('reasoning_budget_tokens', 'thinking_budget_tokens'):
            if field not in result:
                continue
            value = result[field]
            if type(value) is not int or value < -1:
                raise QwenContextError('invalid_reasoning_budget',
                                       'Бюджет рассуждения Qwen должен быть целым числом от -1.')
            if value >= 0:
                budget = min(budget, value)
        result['reasoning_budget_tokens'] = budget
        if 'thinking_budget_tokens' in result:
            result['thinking_budget_tokens'] = budget
    return result


def is_sft_model(model):
    return str(model or '').rsplit('/', 1)[-1].strip().lower() in {
        'sft-nemotron-14b', 'sft teacher nemotron 14b'}


def is_imperum_model(model):
    return str(model or '').rsplit('/', 1)[-1].strip().lower() in {
        'imperum-cybersecurityllm-v1.0', 'imperum cybersecurityllm v1.0'}


def is_laguna_model(model):
    return str(model or '').rsplit('/', 1)[-1].strip().lower() in {
        'laguna-xs-2.1', 'laguna xs 2.1'}


def is_ornith_max_model(model):
    return str(model or '').rsplit('/', 1)[-1].strip().lower() in {
        'ornith-1.5-max', 'ornith 1.5 max'}


def is_ornith_model(model):
    return str(model or '').rsplit('/', 1)[-1].strip().lower() in {
        'ornith-1.5-35b-a3b', 'ornith 1.5 35b-a3b', 'ornith-1.5-max', 'ornith 1.5 max'}


def is_muse_model(model):
    name = str(model or '').rsplit('/', 1)[-1].strip().lower()
    return name in {'muse-glimmer-30b', 'muse glimmer 30b'}


def is_medgemma_model(model):
    return str(model or '').rsplit('/', 1)[-1].strip().lower() in {
        'medgemma-27b-q6k', 'medgemma-27b-it', 'medgemma-27b-multimodal-q6k',
        'medgemma 27b multimodal q6_k'}


def is_obliterated_model(model):
    name = str(model or '').rsplit('/', 1)[-1].strip().lower()
    return name in {'qwen3.8-27b-obliterated-v3-q5km',
                    'qwen 3.8 27b obliterated v3'}


def reasoning_text(message):
    """Accept both spellings, deduplicating identical aliases in one object."""
    values = []
    for key in ('reasoning_content', 'reasoning'):
        value = message.get(key)
        if isinstance(value, str) and value and value not in values:
            values.append(value)
    return ''.join(values)


def normalize_effort_fields(payload):
    """Preserve Muse's four levels and the existing Bonsai effort aliases."""
    if is_qwen38_original_model(payload.get('model')):
        kwargs = payload.setdefault('chat_template_kwargs', {})
        if not isinstance(kwargs, dict):
            raise ValueError('chat_template_kwargs must be an object')
        reasoning = payload.get('reasoning')
        effort = kwargs.get('reasoning_effort', payload.get('reasoning_effort',
            reasoning.get('effort') if isinstance(reasoning, dict) else None))
        kwargs.setdefault('preserve_thinking', True)
        kwargs.setdefault('enable_thinking', True)
        if effort is None:
            return
        if not isinstance(effort, str) or effort not in ('', 'none', 'off', 'low', 'medium', 'xhigh'):
            raise ValueError('Qwen3.8-27B reasoning effort must be low, medium or xhigh; none disables thinking')
        if effort in ('', 'none', 'off'):
            # The model's template rejects "none" as a tier. Use its separate
            # switch, and leave the native xhigh default for an unset tier.
            kwargs['enable_thinking'] = effort == ''
            kwargs.pop('reasoning_effort', None)
            payload.pop('reasoning_effort', None)
            if isinstance(reasoning, dict):
                reasoning.pop('effort', None)
            return
        kwargs['enable_thinking'] = True
        kwargs['reasoning_effort'] = effort
        payload['reasoning_effort'] = effort
        if isinstance(reasoning, dict):
            reasoning['effort'] = effort
        # Original Qwen3.8 uses trained template instructions, not token-budget tiers.
        return
    if is_ornith_model(payload.get('model')) or is_whittle_model(payload.get('model')):
        kwargs = payload.setdefault('chat_template_kwargs', {})
        if not isinstance(kwargs, dict):
            raise ValueError('chat_template_kwargs must be an object')
        reasoning = payload.get('reasoning')
        effort = payload.get('reasoning_effort',
            reasoning.get('effort') if isinstance(reasoning, dict) else kwargs.get('reasoning_effort'))
        if is_whittle_model(payload.get('model')):
            # An explicit template effort survives gateways normalizing xhigh to high.
            effort = kwargs.get('reasoning_effort', effort)
        if effort is None:
            return  # Use the effort and budget selected in the server panel.
        budgets = {'default': -1, 'none': 0, 'off': 0, 'minimal': 512, 'low': 1024,
                   'medium': 4096, 'high': 8192, 'xhigh': 12288, 'max': -1}
        if not isinstance(effort, str) or effort not in budgets:
            name = 'Whittle' if is_whittle_model(payload.get('model')) else 'Ornith'
            raise ValueError('Unsupported ' + name + ' reasoning effort')
        kwargs['enable_thinking'] = effort not in ('none', 'off')
        # These templates switch thinking on/off; effort presets use the
        # sampler's native token budget rather than trained model-level tiers.
        if effort != 'default' and not any(key in payload for key in ('reasoning_budget_tokens', 'thinking_budget_tokens')):
            budget = budgets[effort]
            output = next((payload[key] for key in ('max_completion_tokens', 'max_tokens', 'max_output_tokens', 'n_predict')
                           if type(payload.get(key)) is int and payload[key] > 0), 16384)
            payload['reasoning_budget_tokens'] = min(budget, max(0, output - 1024)) if budget > 0 else budget
        return
    if is_imperum_model(payload.get('model')) or is_laguna_model(payload.get('model')):
        # These models expose a binary thinking switch.
        kwargs = payload.setdefault('chat_template_kwargs', {})
        if not isinstance(kwargs, dict):
            raise ValueError('chat_template_kwargs must be an object')
        if is_imperum_model(payload.get('model')):
            kwargs.setdefault('enable_thinking', False)
        reasoning = payload.get('reasoning')
        effort = payload.get('reasoning_effort',
            reasoning.get('effort') if isinstance(reasoning, dict) else None)
        if effort is not None:
            kwargs['enable_thinking'] = effort not in ('none', 'off')
        return
    if is_medgemma_model(payload.get('model')):
        return  # Low/Medium/High belong to RAG depth, not the Gemma template.
    if is_obliterated_model(payload.get('model')):
        kwargs = payload.setdefault('chat_template_kwargs', {})
        if not isinstance(kwargs, dict):
            raise ValueError('chat_template_kwargs must be an object')
        reasoning = payload.get('reasoning')
        # Responses and Chat Completions must drive the same binary switch.
        # The OBLITERATED template does not implement different effort levels.
        if isinstance(reasoning, dict) and 'effort' in reasoning:
            effort = reasoning['effort']
        elif 'reasoning_effort' in payload:
            effort = payload['reasoning_effort']
        else:
            effort = kwargs.get('reasoning_effort')
        if effort is not None and not isinstance(effort, str):
            raise ValueError('reasoning effort must be a string')
        effort = (effort or '').strip().lower()
        # Override a stale explicit flag: the selected effort is authoritative.
        kwargs['enable_thinking'] = bool(effort) and effort not in ('none', 'off')
        return
    if is_muse_model(payload.get('model')):
        kwargs = payload.setdefault('chat_template_kwargs', {})
        if not isinstance(kwargs, dict):
            raise ValueError('chat_template_kwargs must be an object')
        reasoning = payload.get('reasoning')
        # Bifrost can lower xhigh to high. A client-supplied template strength
        # survives that conversion and takes precedence over the lowered field.
        effort = kwargs.get('reasoning_strength', kwargs.get('reasoning_effort',
            payload.get('reasoning_effort', reasoning.get('effort') if isinstance(reasoning, dict) else None)))
        if effort is not None:
            if effort not in ('low', 'medium', 'high', 'xhigh'):
                raise ValueError('Muse Glimmer reasoning effort must be low, medium, high or xhigh')
            kwargs['reasoning_strength'] = effort
            if 'reasoning_effort' in kwargs:
                kwargs['reasoning_effort'] = effort
            if 'reasoning_effort' in payload:
                payload['reasoning_effort'] = effort
            if isinstance(reasoning, dict) and 'effort' in reasoning:
                reasoning['effort'] = effort
        return
    # Bifrost lowers xhigh to high for models outside its OpenAI allowlist.
    # The model template calls its highest level xhigh and rejects high.
    for container, field in (
        (payload, 'reasoning_effort'),
        (payload.get('chat_template_kwargs'), 'reasoning_effort'),
        (payload.get('reasoning'), 'effort'),
    ):
        if isinstance(container, dict) and container.get(field) == 'high':
            container[field] = 'xhigh'
        if isinstance(container, dict) and container.get(field) == 'none':
            # Prism's Responses adapter does not reliably translate effort=none.
            # Use the template switch shared by Chat and Responses requests.
            kwargs = payload.setdefault('chat_template_kwargs', {})
            if not isinstance(kwargs, dict):
                raise ValueError('chat_template_kwargs must be an object')
            kwargs['enable_thinking'] = False


def normalize_request(payload):
    result = copy.deepcopy(payload)
    if is_sft_model(result.get('model')):
        for key in ('reasoning_effort', 'reasoning', 'chat_template_kwargs'):
            result.pop(key, None)
        result['reasoning_format'] = 'deepseek'
        return result
    if is_medgemma_model(result.get('model')):
        return result
    kwargs = result.setdefault('chat_template_kwargs', {})
    if not isinstance(kwargs, dict):
        raise ValueError('chat_template_kwargs must be an object')
    if not is_muse_model(result.get('model')):
        if kwargs.get('preserve_thinking') is False:
            raise ValueError('Qwen route requires preserve_thinking to be true')
        if result.get('reasoning_effort') == 'none':
            kwargs['enable_thinking'] = False
        else:
            kwargs.setdefault('enable_thinking', not is_imperum_model(result.get('model')))
        kwargs['preserve_thinking'] = True
        if 'reasoning_effort' in result:
            kwargs.setdefault('reasoning_effort', result['reasoning_effort'])
    normalize_effort_fields(result)
    result['reasoning_format'] = 'deepseek'
    if 'reasoning_budget_message' in result and not isinstance(result['reasoning_budget_message'], str):
        raise ValueError('reasoning_budget_message must be a string')
    messages = []
    for original in result.get('messages', []):
        if original.get('role') != 'assistant':
            messages.append(original)
            continue
        msg = dict(original)
        reason = reasoning_text(msg)
        msg.pop('reasoning', None)
        if reason:
            msg['reasoning_content'] = reason
        visible = msg.get('content')
        if isinstance(visible, str):
            visible = visible.strip()
        if not visible and not msg.get('tool_calls'):
            # A cancelled reasoning-only turn is not an ordinary assistant turn.
            continue
        messages.append(msg)
    result['messages'] = messages
    return result


class ChoiceState:
    def __init__(self):
        self.has_content = False
        self.has_tools = False
        self.finish_reason = None

    def delta(self, source):
        result = {k: v for k, v in source.items() if k not in ('reasoning', 'reasoning_content')}
        content = source.get('content')
        if content is not None and not isinstance(content, str):
            raise ValueError('Native Qwen content must be a string or null')
        self.has_content |= bool(content and content.strip())
        reason = reasoning_text(source)
        if reason:
            result['reasoning_content'] = reason
        self.has_tools |= bool(source.get('tool_calls'))
        return result

    def status(self, cause=None):
        cause = cause or ('max_tokens' if self.finish_reason == 'length' else None)
        formed = self.has_content or self.has_tools
        if not formed:
            return {'status': 'final_answer_not_formed', 'cause': cause or 'empty_answer',
                    'message': 'Финальный ответ не сформирован'}
        if cause or self.finish_reason not in ('stop', 'tool_calls', 'function_call'):
            return {'status': 'final_answer_incomplete', 'cause': cause or 'upstream_disconnect',
                    'message': 'Финальный ответ не завершён'}
        return {'status': 'completed', 'cause': self.finish_reason}


def error_payload(status):
    return {'error': {'type': status['status'], 'code': status['cause'], 'message': status['message']}}


def sse(obj):
    return ('data: ' + json.dumps(obj, ensure_ascii=False, separators=(',', ':')) + '\n\n').encode()


class SSEDecoder:
    """SSE frames and UTF-8 may be split at any byte; decode only full frames."""
    def __init__(self):
        self.buffer = b''
        self.lines = []
        self.size = 0

    def feed(self, chunk):
        self.buffer += chunk
        if len(self.buffer) + self.size > 4 * 1024 * 1024:
            raise ValueError('SSE event exceeds 4 MiB')
        events = []
        while b'\n' in self.buffer:
            line, self.buffer = self.buffer.split(b'\n', 1)
            line = line.removesuffix(b'\r')
            if not line:
                if self.lines:
                    events.append(b'\n'.join(self.lines).decode('utf-8'))
                self.lines = []
                self.size = 0
            elif line.startswith(b'data:'):
                self.lines.append(line[5:].removeprefix(b' '))
                self.size += len(line)
        return events


class ChatStream:
    def __init__(self):
        self.choices = {}
        self.terminal = False
        self.status = None

    def process(self, obj):
        if self.terminal:
            return []
        if 'error' in obj:
            return self.abort('upstream_error')
        result = copy.deepcopy(obj)
        states = []
        for choice in result.get('choices', []):
            state = self.choices.setdefault(choice.get('index', 0), ChoiceState())
            finish = choice.get('finish_reason')
            state.finish_reason = finish or state.finish_reason
            choice['delta'] = state.delta(choice.get('delta', {}))
            if finish:
                states.append(state.status())
        failure = next((st for st in states if st['status'] == 'final_answer_not_formed'), None)
        if failure:
            # Do not advertise a normal terminal choice before the structured error.
            for choice in result.get('choices', []):
                choice['finish_reason'] = None
            self.status = failure
            self.terminal = True
            return [sse(result), sse(error_payload(failure)), b'data: [DONE]\n\n']
        return [sse(result)]

    def done(self):
        if self.terminal:
            return []
        if not self.choices or any(s.finish_reason is None for s in self.choices.values()):
            return self.abort('upstream_disconnect')
        self.status = next((s.status() for s in self.choices.values() if s.status()['status'] != 'completed'),
                           {'status': 'completed', 'cause': 'stop'})
        self.terminal = True
        return [b'data: [DONE]\n\n']

    def abort(self, cause):
        if self.terminal:
            return []
        chunks = []
        for index, state in self.choices.items():
            pending = state.delta({})
            if pending:
                chunks.append(sse({'choices': [{'index': index, 'delta': pending, 'finish_reason': None}]}))
        statuses = [s.status(cause) for s in self.choices.values()] or [ChoiceState().status(cause)]
        self.status = next((s for s in statuses if s['status'] == 'final_answer_not_formed'), statuses[0])
        self.terminal = True
        return chunks + [sse(error_payload(self.status)), b'data: [DONE]\n\n']


def normalize_response(response):
    result = copy.deepcopy(response)
    statuses = []
    for choice in result.get('choices', []):
        state = ChoiceState()
        state.finish_reason = choice.get('finish_reason')
        choice['message'] = state.delta(choice.get('message', {}))
        choice['message'].setdefault('content', '')
        statuses.append(state.status())
    if not statuses:
        statuses.append(ChoiceState().status())
    failure = next((st for st in statuses if st['status'] != 'completed'), None)
    if failure:
        result.update(error_payload(failure))
    return result, failure or {'status': 'completed', 'cause': 'stop'}
