'use strict';

const assert = require('node:assert/strict');
const { performance } = require('node:perf_hooks');

const url = process.env.THUNDER_CHAT_COMPLETIONS_URL;
const alias = 'qwen3.8-27b-q6k';
const story = 'A little bird made a nest near a small tree. The river ran past the tree. '.repeat(3);
const sends = [];
const nativeFetch = globalThis.fetch.bind(globalThis);
globalThis.fetch = async (target, options) => {
  const request = JSON.parse(options.body);
  sends.push({ at: performance.now(), slot: request.id_slot });
  return nativeFetch(target, options);
};
const hook = require('../overlay/qwen-latency.cjs');
hook.wrapFetch();

async function completion(messages) {
  const payload = {
    model: alias, messages, temperature: 0, max_tokens: 96,
    stop: ['.', '!', '?'], reasoning_effort: 'none',
  };
  if (!process.env.THUNDER_TEST_OPENAI_SDK) {
    const response = await fetch(url, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
    });
    assert.equal(response.status, 200);
    const result = await response.json();
    assert.equal(result.object, 'chat.completion');
    return result;
  }

  const OpenAI = require(process.env.THUNDER_TEST_OPENAI_SDK);
  const client = new OpenAI({
    apiKey: 'offline-fixture', baseURL: url.replace('/chat/completions', ''), maxRetries: 0,
  });
  const { data: stream, response } = await client.chat.completions.create({
    ...payload, stream: true, stream_options: { include_usage: true },
  }).withResponse();
  assert.equal(response.status, 200);
  let text = '', reason, usage, timings;
  for await (const chunk of stream) {
    text += chunk.choices?.[0]?.delta?.content || '';
    reason = chunk.choices?.[0]?.finish_reason || reason;
    usage = chunk.usage || usage;
    timings = chunk.timings || timings;
  }
  return { choices: [{ message: { role: 'assistant', content: text }, finish_reason: reason }], usage, timings };
}

// The fixture implements the lifecycle methods wrapped on LibreChat's AgentClient.
// All three requests use the production hook, bridge and native HTTP server.
class AgentLifecycle {
  constructor() {
    this.options = {
      agent: { model: alias, endpoint: 'Bifrost' }, req: { body: { spec: 'qwen38' } },
    };
  }
  async chatCompletion(messages, afterResponse) {
    const result = await completion(messages);
    if (afterResponse) await afterResponse(result);
    return result;
  }
  async titleConvo() {
    return completion([{ role: 'user', content: 'Choose a title for a short story about a boat.' }]);
  }
  async runMemory() {
    return completion([{ role: 'user', content: 'Summarize the events.' }]);
  }
}
hook.instrument(AgentLifecycle);

async function main() {
  const client = new AgentLifecycle();
  const messages = [{ role: 'user', content: story }];
  const firstReceived = Promise.withResolvers();
  const resume = Promise.withResolvers();
  const first = client.chatCompletion(messages, async result => {
    firstReceived.resolve(result);
    await resume.promise;
  });
  const foreground = await Promise.race([firstReceived.promise, first]);
  const background = client.titleConvo();
  let releasedAt;
  try {
    await new Promise(resolve => setTimeout(resolve, 150));
    assert.equal(sends.length, 1, 'helper reached transport during foreground work');
  } finally {
    releasedAt = performance.now();
    resume.resolve();
  }
  await first;
  const helper = await background;
  const followup = await client.chatCompletion([
    ...messages, foreground.choices[0].message, { role: 'user', content: 'What happened next?' },
  ]);
  assert.deepEqual(sends.map(row => row.slot), [0, 1, 0]);
  const delay = Math.round(sends[1].at - releasedAt);
  assert.ok(delay >= 1150, 'helper quiet interval missing');
  const counts = [foreground, helper, followup].map(result => {
    const choice = result.choices[0];
    assert.equal(choice.message.role, 'assistant');
    assert.ok(choice.message.content.length > 0);
    assert.equal(choice.finish_reason, 'stop');
    assert.ok(result.usage.completion_tokens > 0);
    const cached = result.timings?.cache_n ?? result.usage.prompt_tokens_details?.cached_tokens;
    assert.ok(Number.isInteger(cached), 'native cache counter missing');
    const processed = result.timings?.prompt_n;
    assert.equal(processed + cached, result.usage.prompt_tokens);
    return {
      prompt: result.usage.prompt_tokens, cached, processed, completion: result.usage.completion_tokens,
      finish_reason: choice.finish_reason,
    };
  });
  assert.equal(counts[0].cached, 0);
  assert.equal(counts[1].cached, 0);
  assert.ok(counts[2].cached >= counts[0].prompt - 2, 'expected first foreground prompt to be reused');
  console.log(JSON.stringify({ slots: sends.map(r => r.slot), helper_delay_ms: delay, counts }));
}
main().catch(error => { console.error(error.message); process.exitCode = 1; });
