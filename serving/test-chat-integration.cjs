'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { generatePlan } = require('./trained-q4-chat.cjs');

function transport(content, finishReason = 'stop', promptTokens = 607) {
  const calls = [];
  return { calls, fetchImpl: async (url, options) => {
    calls.push({ url, payload: options.body ? JSON.parse(options.body) : undefined });
    const path = new URL(url).pathname;
    let value;
    if (path === '/props') value = { default_generation_settings: { n_ctx: 2048 } };
    else if (path === '/apply-template') value = { prompt: 'model-native formatted synthetic prompt' };
    else if (path === '/tokenize') value = { tokens: Array(promptTokens).fill(1) };
    else if (path === '/v1/chat/completions') value = { choices: [{ message: { content }, finish_reason: finishReason }] };
    else throw new Error('Unexpected destination');
    return { ok: true, json: async () => value };
  }};
}
const base = { completionUrl: 'http://127.0.0.1:8080/completion' };

test('uses chat messages and a joint context/output budget', async () => {
  const io = transport('# Workout\nWarm-up, exercises and cool-down.');
  const plan = await generatePlan('synthetic request', { ...base, fetchImpl: io.fetchImpl });
  assert.ok(plan.startsWith('# Workout'));
  const call = io.calls.at(-1);
  assert.equal(new URL(call.url).pathname, '/v1/chat/completions');
  assert.equal(call.payload.messages[1].content, 'synthetic request');
  assert.equal(call.payload.max_tokens, 1280);
  assert.ok(607 + call.payload.max_tokens + 32 <= 2048);
  assert.equal(io.calls.length, 4);
});
test('rejects whitespace-only output without retrying or reporting success', async () => {
  const io = transport(' \n\t');
  await assert.rejects(generatePlan('synthetic', { ...base, fetchImpl: io.fetchImpl }), e => e.code === 'empty_model_content' && e.status === 502);
  assert.equal(io.calls.filter(c => c.url.endsWith('/v1/chat/completions')).length, 1);
});
test('overlong input fails before generation and is not silently truncated', async () => {
  const io = transport('unused', 'stop', 2000);
  await assert.rejects(generatePlan('synthetic', { ...base, fetchImpl: io.fetchImpl }), e => e.code === 'request_too_long' && e.status === 413);
  assert.equal(io.calls.length, 3);
});
test('a capped partial plan is not returned as complete', async () => {
  const io = transport('# Half a workout', 'length');
  await assert.rejects(generatePlan('synthetic', { ...base, fetchImpl: io.fetchImpl }), e => e.code === 'incomplete_model_output');
});
test('removes echoed transport markers', async () => {
  const io = transport(' # Workout [/INST]<|eot_id|> ');
  assert.equal(await generatePlan('synthetic', { ...base, fetchImpl: io.fetchImpl }), '# Workout');
});
test('does not redirect user requests to an external provider', async () => {
  let called = false;
  await assert.rejects(generatePlan('synthetic', { completionUrl: 'https://example.com/completion', fetchImpl: async () => { called = true; } }), e => e.code === 'unexpected_model_destination');
  assert.equal(called, false);
});
