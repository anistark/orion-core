---
title: Events
description: The AgentEvent stream that powers real-time, reactive UIs.
---

The agent emits events as it processes a turn. Subscribe to the `AgentEvent` stream to build reactive UIs: stream tokens to the screen, show tool progress, and render a live context-budget gauge.

Events arrive through an unbounded channel (`tokio::sync::mpsc`). You either supply the sender to `agent.prompt(text, backend, tx)` or let `agent.prompt_stream(text, backend)` create the channel for you.

![A turn emits AgentStart, then MessageDelta events as the N tokens stream in, a ContextBudget reading with used and max tokens, ToolExecStart/End when a tool runs, and finally AgentEnd.](../../../assets/diagrams/orion-core-events.png)

*The shape of a turn: a small set of typed events your UI subscribes to, so it never has to reach inside the harness to know what's happening.*

## A simple prompt

```text
AgentStart
MessageStart    { user message }
MessageEnd      { user message }
TurnStart
ContextBudget   { used: 120, max: 4096, included: 5, pruned: 0 }
MessageDelta    { delta: "Hello", tokens: 1, tps: 45.2 }
MessageDelta    { delta: " there", tokens: 2, tps: 46.1 }
MessageDelta    { delta: "!", tokens: 3, tps: 44.8 }
GenerationStats { tokens_generated: 3, prompt_tokens: 120, ... }
MessageEnd      { assistant message }
TurnEnd         { message, tool_results: [] }
AgentEnd        { messages: [...] }
```

## A prompt with tool calls

When the model calls a tool, the agent runs it, feeds the result back, and starts a new turn so the model can respond to it:

```text
AgentStart
MessageStart    { user message }
MessageEnd      { user message }
TurnStart
ContextBudget   ...
MessageDelta    ...
GenerationStats { tokens_generated, prompt_tokens, ... }
MessageEnd      { assistant message with tool_calls }
ToolExecStart   { tool_call_id, tool_name, args }
ToolExecUpdate  { partial progress }
ToolExecEnd     { result }
MessageStart    { tool_result message }
MessageEnd      { tool_result message }
TurnEnd         { message, tool_results: [...] }
TurnStart                            ← new turn: LLM responds to tool result
MessageDelta    ...
GenerationStats { ... }
MessageEnd      { final assistant message }
TurnEnd         { message, tool_results: [] }
AgentEnd        { messages: [...] }
```

If an [approval hook](../tools/#gating-tool-calls) denies a call, `ToolDenied` takes the place of the `ToolExecStart` / `ToolExecUpdate` / `ToolExecEnd` trio. The tool never runs, but a tool-result message (marked `is_error`) is still appended so the model sees the refusal and the loop continues. A call whose [arguments do not fit](../tools/#checked-arguments) emits `ToolExecStart` and a `ToolExecEnd` with the error, as a call to an unknown tool does. Calls that [overlap](../tools/#overlapping-calls) have their events mixed, so tell them apart by `tool_call_id`. A call skipped because the run was stopped has only its tool-result message, also marked `is_error`.

Pending results, the inbox and child agents add three more events: `ToolResolved`, `Paused` and `Nested`. [Long-running work](../long-running/#event-sequences) shows where they fall in a run.

## All event types

| Event | When | Key data |
|-------|------|----------|
| `AgentStart` | Processing begins | - |
| `AgentEnd` | All done | Every message the run added, other than the prompt's own |
| `TurnStart` | New LLM call begins | - |
| `TurnEnd` | LLM call + tools done | Assistant message, tool results |
| `MessageStart` | A user or tool-result message added (an assistant message streams as `MessageDelta` instead) | Full message |
| `MessageDelta` | Each streamed token | `delta`, `tokens_generated`, `tokens_per_sec` |
| `GenerationStats` | Each completed ordinary LLM generation | `tokens_generated`, `prompt_tokens`, timing |
| `SummarizationStats` | Each successful summary fold | Same statistics, `messages_summarized` |
| `MessageEnd` | Message complete | Full message |
| `ToolExecStart` | Tool begins running | Tool name, args |
| `ToolExecUpdate` | Tool streams progress | Partial output |
| `ToolExecEnd` | Tool finished | Result, `is_error`, `pending` |
| `ToolDenied` | Approval hook blocked a call | Tool name, `reason` |
| `ToolResolved` | A pending call's result arrived through the inbox | Result |
| `Paused` | Run ended to wait on pending calls | The pending calls |
| `Nested` | A child agent's event, from `ToolContext::run_child` | Call id, the child's event |
| `ContextBudget` | After context prep | Tokens used/max, messages included/pruned |
| `Warning` | Non-fatal issue | Warning text |
| `Error` | Fatal error | Error text |

## Metering usage with `GenerationStats`

Exactly one `GenerationStats` is emitted per completed ordinary LLM generation within a run (`prompt()` or `resume()`), always before that turn's `MessageEnd` and before the closing `AgentEnd`. When tools fire, a single run spans several ordinary generations, so **summing** the `tokens_generated` / `prompt_tokens` across every `GenerationStats` in a run yields the totals for those completed iterations, with no gaps and no double counting. This contract is pinned by tests. (A generation that aborts or errors before completing produces no result and so emits no `GenerationStats`.)

The `GenerationStats` guarantee covers ordinary LLM iterations, not internal summarization. A successful summarization that folds earlier messages emits one separate `SummarizationStats` with the same timing and token fields and `messages_summarized`. To include successful summarization usage, sum both event types. If no summary was folded, no `SummarizationStats` is emitted.

## Match with a wildcard arm

`AgentEvent` is `#[non_exhaustive]`. Always include a `_ => {}` arm so new variants in a future minor release don't break your build:

```rust
while let Some(event) = rx.recv().await {
    match event {
        AgentEvent::MessageDelta { delta, .. } => print!("{delta}"),
        AgentEvent::Error { message } => eprintln!("Error: {message}"),
        _ => {}
    }
}
```
