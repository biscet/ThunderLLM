'use strict';

const { AsyncLocalStorage } = require('node:async_hooks');
const { setTimeout: delay } = require('node:timers/promises');
const scope = new AsyncLocalStorage();
const model = process.env.THUNDER_QWEN_MODEL || 'qwen3.8-27b-q6k';
const endpoint = process.env.THUNDER_QWEN_ENDPOINT || 'Bifrost';
const preset = process.env.THUNDER_QWEN_PRESET || 'qwen38';
// Set this to the exact completion URL used by the selected LibreChat endpoint.
const completionURL = process.env.THUNDER_CHAT_COMPLETIONS_URL;
let foregroundCount = 0;
let idleSince = 0;
let installed = false;

function applies(req, agent, fallbackModel) {
  return (agent?.model || req?.body?.model || fallbackModel) === model &&
    (agent?.endpoint || req?.body?.endpoint) === endpoint;
}

function skipPresearch(text) {
  return /(?:^|[\s,;.!?])(?:без (?:веб[- ]?)?поиска|не (?:ищи|ищите) в интернете|without (?:web )?search|do not (?:browse|search the web)|no web search)[.!?\s]*$/iu.test(text) ||
    /^(?:привет|здравствуй(?:те)?|доброе утро|добрый (?:день|вечер)|hi|hello)[.!?\s]*$/iu.test(text);
}

function mainFinished() {
  const turn = scope.getStore();
  if (turn?.finish) turn.finish();
}

function instrument(AgentClient) {
  const proto = AgentClient.prototype;
  const { chatCompletion, runMemory, titleConvo } = proto;
  proto.chatCompletion = async function (...args) {
    const { req, agent } = this.options || {};
    if (!applies(req, agent, this.model)) return chatCompletion.apply(this, args);
    if (agent?.presearchPlan && req?.body?.spec === preset &&
        typeof req.body.text === 'string' && skipPresearch(req.body.text.trim())) {
      this.options.agent = { ...agent, presearchPlan: undefined };
    }
    foregroundCount++;
    let ended = false;
    const finish = () => {
      if (ended) return;
      ended = true;
      if (--foregroundCount === 0) idleSince = Date.now();
    };
    try {
      return await scope.run({ role: 'foreground', finish }, () => chatCompletion.apply(this, args));
    } finally {
      finish();
    }
  };
  proto.runMemory = function (...args) {
    if (!scope.getStore()) return runMemory.apply(this, args);
    return scope.run({ role: 'helper' }, () => runMemory.apply(this, args));
  };
  proto.titleConvo = function (...args) {
    const { req, agent } = this.options || {};
    if (!applies(req, agent, this.model)) return titleConvo.apply(this, args);
    return scope.run({ role: 'helper' }, () => titleConvo.apply(this, args));
  };
}

function wrapFetch() {
  if (installed || !completionURL) return;
  const destination = new URL(completionURL).href;
  const original = globalThis.fetch.bind(globalThis);
  globalThis.fetch = async (input, init) => {
    const role = scope.getStore()?.role;
    const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input?.url;
    if (!role || url !== destination || typeof init?.body !== 'string') return original(input, init);
    let payload;
    try {
      payload = JSON.parse(init.body);
    } catch {
      return original(input, init);
    }
    if (payload?.model !== model) return original(input, init);
    if (role === 'helper') {
      while (foregroundCount > 0 || Date.now() - idleSince < 1200) {
        await delay(100, undefined, { signal: init.signal });
      }
    }
    return original(input, { ...init, body: JSON.stringify({ ...payload, id_slot: role === 'foreground' ? 0 : 1 }) });
  };
  installed = true;
}

// Only the named preset opts into deferral. Preserve every explicit tool policy.
function deferredOptions(req, agent, enabled, existing) {
  return enabled && applies(req, agent) && req?.body?.spec === preset ? { ...existing } : null;
}

function deferCatalog(options, names) {
  if (!options) return;
  for (const name of names) {
    if (typeof name === 'string' && /_mcp_(?:context7|deepwiki|reader)$/i.test(name) && !Object.hasOwn(options, name)) {
      options[name] = { defer_loading: true };
    }
  }
}

module.exports = { instrument, mainFinished, wrapFetch, skipPresearch, deferredOptions, deferCatalog };
