# Saved chat-format integration repair

`trained-q4-chat.cjs` is the saved helper from the 20 November repair; its bytes
are unchanged. `test-chat-integration.cjs` contains the original six transport
tests. Run them with Node.js 18+:

```sh
node --test serving/test-chat-integration.cjs
```

The tests use mocked responses. They do not contact the website or any inference
server. No dependencies, database, credentials or model weights are needed.

The helper expects an already validated user-context string and an explicit
loopback model URL supplied by the calling application. It calls native template
and token-count endpoints before chat generation, constrains output to the
available context and reports empty/capped answers as errors without retries.

This is a reusable integration component, not the entire production application.
Application authentication, input validation, routing and full operational
configuration are outside this saved helper. A nonempty output is not evidence
of correct or clinically appropriate workout instructions. The historical
specialist system prompt is an instruction string, not a credential.
