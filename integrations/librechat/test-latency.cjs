'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');

test('selected foreground and helper slots preserve unrelated requests and explicit tool settings', async () => {
  const url = 'http://model.invalid/v1/chat/completions';
  process.env.THUNDER_CHAT_COMPLETIONS_URL = url;
  const sent = [];
  globalThis.fetch = async (target, options) => {
    sent.push({ target, data: JSON.parse(options.body) });
    return new Response('OK');
  };
  const helper = require('./overlay/qwen-latency.cjs');
  const payload = { model: 'qwen3.8-27b-q6k', messages: [{ role: 'user', content: 'fixture' }] };
  const post = (target, value) => fetch(target, { method: 'POST', body: JSON.stringify(value) });
  class Client {
    constructor() {
      this.options = {
        agent: { model: payload.model, endpoint: 'Bifrost', presearchPlan: {} },
        req: { body: { spec: 'qwen38', text: 'без поиска' } },
      };
    }
    chatCompletion() { return post(url, payload); }
    titleConvo() { return post(url, payload); }
    runMemory() { return post(url, payload); }
  }
  helper.wrapFetch();
  helper.instrument(Client);
  const client = new Client();
  await client.chatCompletion();
  assert.equal(sent.at(-1).data.id_slot, 0);
  assert.equal(client.options.agent.presearchPlan, undefined);
  await client.titleConvo();
  assert.equal(sent.at(-1).data.id_slot, 1);
  await post(url, payload);
  assert.deepEqual(sent.at(-1).data, payload);
  client.options.agent.endpoint = 'Unrelated';
  client.options.agent.presearchPlan = {};
  await client.chatCompletion();
  assert.deepEqual(client.options.agent.presearchPlan, {});
  assert.deepEqual(sent.at(-1).data, payload);
  assert.equal(helper.skipPresearch('find documents about greetings'), false);
  assert.equal(helper.skipPresearch('No web search!'), true);
  const options = helper.deferredOptions(client.options.req, { model: payload.model, endpoint: 'Bifrost' }, true,
    { chosen_mcp_reader: { defer_loading: false } });
  helper.deferCatalog(options, ['new_mcp_deepwiki', 'chosen_mcp_reader', 'other']);
  assert.deepEqual(options, { new_mcp_deepwiki: { defer_loading: true }, chosen_mcp_reader: { defer_loading: false } });
});
