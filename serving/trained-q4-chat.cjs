'use strict';

class PlanGenerationError extends Error {
  constructor(code, status, publicMessage) {
    super(code);
    this.code = code;
    this.status = status;
    this.publicMessage = publicMessage;
  }
}

async function generatePlan(userContext, { completionUrl, timeoutMs = 120000, fetchImpl = globalThis.fetch } = {}) {
  const target = new URL(completionUrl);
  if (!['127.0.0.1', 'localhost', '[::1]'].includes(target.hostname) || target.username || target.password) {
    throw new PlanGenerationError('unexpected_model_destination', 502, 'The local model connection needs attention.');
  }
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), Math.min(Number(timeoutMs) || 120000, 120000));
  const messages = [
    { role: 'system', content: 'You are a certified strength & conditioning specialist. Generate safe, personalized workout plans.' },
    { role: 'user', content: userContext },
  ];
  async function call(path, payload) {
    const response = await fetchImpl(target.origin + path, {
      method: payload ? 'POST' : 'GET',
      headers: { 'Content-Type': 'application/json' },
      ...(payload ? { body: JSON.stringify(payload) } : {}),
      signal: controller.signal,
    });
    if (!response.ok) {
      throw new PlanGenerationError('model_http_error', 502, 'The local model could not complete this request.');
    }
    return response.json();
  }
  try {
    const properties = await call('/props');
    const context = Math.min(2048, Number(properties.default_generation_settings?.n_ctx) || 2048);
    const rendered = await call('/apply-template', { messages });
    if (typeof rendered.prompt !== 'string' || !rendered.prompt) {
      throw new PlanGenerationError('invalid_chat_template', 502, 'The model request format needs attention.');
    }
    const tokenized = await call('/tokenize', { content: rendered.prompt, add_special: true, parse_special: true });
    if (!Array.isArray(tokenized.tokens)) {
      throw new PlanGenerationError('invalid_token_count', 502, 'The model could not check this request.');
    }
    const maxTokens = Math.min(1280, context - tokenized.tokens.length - 32);
    if (maxTokens < 128) {
      throw new PlanGenerationError('request_too_long', 413, 'Your request is too long for this server. Shorten extra notes or uploaded text and try again.');
    }
    const result = await call('/v1/chat/completions', {
      messages, max_tokens: maxTokens, temperature: 0, seed: 42, stream: false,
    });
    const choice = result.choices?.[0];
    let plan = choice?.message?.content;
    if (typeof plan !== 'string') {
      throw new PlanGenerationError('missing_model_content', 502, 'The model did not return a workout plan. Please try a shorter request.');
    }
    plan = plan.replace(/\[\/?INST\]|<\|(?:eot_id|end_of_text)\|>|\[end of text\]/g, '').trim();
    if (!plan) {
      throw new PlanGenerationError('empty_model_content', 502, 'The model returned an empty answer. Please try a shorter request.');
    }
    if (choice.finish_reason === 'length') {
      throw new PlanGenerationError('incomplete_model_output', 502, 'The plan could not finish within this server’s limit. Choose fewer training days or shorten extra notes and try again.');
    }
    return plan;
  } catch (error) {
    if (error instanceof PlanGenerationError) throw error;
    if (error?.name === 'AbortError' || controller.signal.aborted) {
      throw new PlanGenerationError('model_timeout', 504, 'The model took too long to respond. Try fewer training days or a shorter request.');
    }
    throw new PlanGenerationError('model_connection_failed', 502, 'Could not complete the request with the local model. Please try again shortly.');
  } finally {
    clearTimeout(timer);
  }
}

module.exports = { generatePlan, PlanGenerationError };
