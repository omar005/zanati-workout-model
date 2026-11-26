# Research and serving architecture

The research pipeline produced an outline, generated sessions separately and
assembled them before applying literal checks and an automated rubric.

```mermaid
flowchart LR
  P[Synthetic profile] --> O[Constrained outline]
  O --> S[Separate session generations]
  S --> A[Assembled plan]
  A --> L[Literal constraint checks]
  A --> J[Automated rubric]
  L --> R[Paired analysis and failed screens]
  J --> R
```

The dated website implementation used a single response. The old raw completion
wrapper could return immediate end-of-sequence; the saved repair used native chat
messages and native template/token counting.

```mermaid
flowchart LR
  U[Validated website request] --> T[Native chat template]
  T --> B[Prompt and output context budget]
  B --> C[Local chat completion]
  C --> E[Reject empty or capped output]
  E --> W[Website response]
```

The saved helper permits loopback inference destinations, uses temperature zero
and seed 42, sets a 32-token margin, caps output at 1,280 tokens and uses a
120-second maximum deadline. It does not retry content generation.

These are delivery properties. They do not enforce that the answer respects
weekdays, injuries, duration, equipment or progression. The historical specialist
system prompt is an instruction string, not a professional credential.
