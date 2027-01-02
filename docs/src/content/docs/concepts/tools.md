---
title: Tools
description: Define tools the model can call, and let the agent run the loop.
---

`Agent::prompt` drives the full tool cycle automatically: it injects your tool schemas into the system prompt, parses the model's tool calls out of its reply, runs the matching tool, appends the result to the conversation, and loops back to the model until it returns a tool-free answer (bounded by `AgentConfig::max_tool_iterations`, default 8). Each step emits `ToolExecStart` / `ToolExecUpdate` / `ToolExecEnd` [events](../events/).

## Defining a tool

Each tool has a name, label, description, a JSON Schema for its parameters, and an async `execute` function. `execute` is handed a `ToolContext` for the call:

- `ctx.call_id()` and `ctx.tool_name()`: which call this is.
- `ctx.is_aborted()` and `ctx.abort_flag()`: the run's stop flag. Stopping a run skips the calls that have not started, but it does not interrupt a running one, so a long tool should check the flag and return early.
- `ctx.update(partial)`: stream progress as a `ToolExecUpdate` event.
- `ctx.forward(event)`: pass an event from work the tool runs into the run, wrapped as `Nested` under this call.
- `ctx.run_child(&mut agent, task, backend)`: run another agent and answer with its reply. See [Long-running work](../long-running/#child-agents).

To run a tool on its own, in a test say, build a context with `ToolContext::detached("call-1", "read_file")`: its events go nowhere and it is never stopped.

```rust
use orion_core::{CoreError, CoreResult, Tool, ToolContext, ToolOutput};
use async_trait::async_trait;

struct ReadFileTool;

#[async_trait]
impl Tool for ReadFileTool {
    fn name(&self) -> &str { "read_file" }
    fn label(&self) -> &str { "Read File" }
    fn description(&self) -> &str { "Read a file from disk" }

    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "File path to read" }
            },
            "required": ["path"]
        })
    }

    async fn execute(
        &self,
        args: serde_json::Value,
        _ctx: &ToolContext,
    ) -> CoreResult<ToolOutput> {
        let path = args["path"].as_str().unwrap_or("");
        let content = std::fs::read_to_string(path)
            .map_err(|e| CoreError::Tool(e.to_string()))?;
        Ok(ToolOutput::new(content).with_details(serde_json::json!({ "path": path })))
    }
}

// Register with the agent.
agent.set_tools(vec![Box::new(ReadFileTool)]);
```

Tool schemas are injected into the system prompt automatically when the context is formatted, so you only register tools. The agent handles the rest.

A tool that starts something slow can return `ToolOutput::pending(..)` and deliver the result later, and a tool can run a whole child agent. See [Long-running work](../long-running/).

## The tool-call convention

Templates advertise (and `parse_tool_calls` reads) a fenced JSON block:

````text
```tool_call
{"name": "read_file", "arguments": {"path": "Cargo.toml"}}
```
````

A JSON **array** invokes several tools in one turn. Parsing is lenient: a ` ```json ` fence, a tag with stray punctuation around it such as ` ```tool_call> `, or a whole-message bare JSON object carrying both `name` and `arguments`, also counts, so smaller models still trigger tools when they drift from the exact format. A call inside `<think>...</think>` is a draft and never runs, also when the block is not closed or its opening tag was part of the prompt. With no tools registered, parsing is skipped entirely and replies pass through verbatim.

## Checked arguments

Before anything else, the agent checks a call's arguments against the tool's `parameters_schema`. A call that misses a `required` field, or gives a field the wrong `type`, does not run. The model gets an error result that names the field, such as ``invalid arguments for read_file: missing required `path` ``, and can send the call again.

The check reads only `type`, `required`, `properties` and `items`, at every depth. Anything else in a schema (`enum`, `pattern`, `anyOf`, `$ref` and so on) lets the call through, so `execute` still has to handle a value that has the right type but makes no sense. An optional field set to `null` counts as left out.

## Overlapping calls

Calls of one turn run one after another. A tool that only reads, such as a web request, can let its calls overlap:

```rust
fn can_overlap(&self) -> bool { true }
```

Neighbouring calls whose tools all say so then run together, up to eight at a time. Any other call runs alone and in its place, so a read the model asked for after a write still comes after it. The [approval hook](#gating-tool-calls) is asked about one call at a time, before any call of the group starts. Results are recorded in call order once the whole group has finished, while `ToolExecStart` and `ToolExecEnd` events arrive as calls start and end. Stopping the run skips the calls of the group that have not started.

If the host drops the run's future while a group is running, none of its results is recorded. The next run then marks every call of the group as interrupted, also those that had already finished.

The calls share one task, so they overlap while they await. A tool that blocks the thread, such as one that uses `std::fs`, holds up the others and gains nothing.

## Gating tool calls

By default the agent runs each tool the moment the model calls it. Install an `ApprovalHook` to authorize calls first (for sandboxing, permission tiers, or a human "the model wants to run `delete_file`. Allow?" confirmation). The hook is consulted once per parsed call, after parsing and **before** execution, except for a call whose [arguments](#checked-arguments) do not fit:

```rust
use std::sync::Arc;
use orion_core::{ApprovalDecision, ApprovalHook, ToolCall};
use async_trait::async_trait;

struct ConfirmDestructive;

#[async_trait]
impl ApprovalHook for ConfirmDestructive {
    async fn review(&self, call: &ToolCall) -> ApprovalDecision {
        if call.name.starts_with("delete_") {
            ApprovalDecision::Deny {
                reason: format!("{} needs confirmation before it can run", call.name),
            }
        } else {
            ApprovalDecision::Approve
        }
    }
}

agent.set_approval_hook(Arc::new(ConfirmDestructive));
```

The hook is `async` and may block for as long as it needs (including awaiting a human decision), so it's never wrapped in an internal timeout. A `Deny` does **not** abort the run: the tool is skipped, the `reason` is appended as an error tool result (so the model sees the refusal and can adapt), and a [`ToolDenied` event](../events/) fires, distinct from an execution failure. The loop then continues. With no hook installed, the tool loop behaves exactly as before.

## Opting out of the `tools` feature

The `Tool` trait and the execution loop live behind the default `tools` feature, which pulls in [`async-trait`](https://crates.io/crates/async-trait) and turns on tokio's `macros` feature, which `ToolContext::run_child` uses. Minimal consumers that only need plain chat can drop it:

```toml
orion-core = { version = "0.8", default-features = false }
```

That also drops the default `chat-backend` feature. Add `features = ["chat-backend"]` back if you drive a hosted chat API.

Tool-call *parsing* (`parse_tool_calls`, `ParsedToolCall`) and `ToolSchema` stay available either way. Only the `Tool` trait, `ToolOutput`, `ToolContext`, and `Agent::set_tools` require the feature.

:::note
The code snippets across these docs mirror compile-checked doctests on the matching API items, so they can't silently drift from the real signatures. Run them in the repo with `cargo test --doc`.
:::
