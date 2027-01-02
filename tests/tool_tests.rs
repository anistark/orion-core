//! End-to-end tests for the agent tool-execution loop.
#![cfg(feature = "tools")]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use orion_core::{
    Agent, AgentConfig, AgentEvent, ApprovalDecision, ApprovalHook, CoreResult, GenerationResult,
    InferenceParams, LlmBackend, Role, TokenCallback, Tool, ToolCall, ToolContext, ToolOutput,
};
use serde_json::json;
use tokio::sync::mpsc;

/// A backend that returns scripted replies, advancing one entry per call.
/// The last entry repeats once the script is exhausted.
struct ScriptedBackend {
    replies: Vec<String>,
    call: AtomicUsize,
}

impl ScriptedBackend {
    fn new(replies: Vec<&str>) -> Self {
        Self {
            replies: replies.into_iter().map(String::from).collect(),
            call: AtomicUsize::new(0),
        }
    }
}

impl LlmBackend for ScriptedBackend {
    fn generate(
        &self,
        _prompt: &str,
        _params: &InferenceParams,
        _abort: Arc<AtomicBool>,
        mut on_token: TokenCallback,
    ) -> CoreResult<GenerationResult> {
        let idx = self.call.fetch_add(1, Ordering::SeqCst);
        let reply = self
            .replies
            .get(idx)
            .or_else(|| self.replies.last())
            .cloned()
            .unwrap_or_default();
        on_token(&reply, 1, 1.0);
        Ok(GenerationResult {
            text: reply.clone(),
            tokens_generated: reply.split_whitespace().count() as u32,
            prompt_tokens: 0,
            tokens_per_sec: 10.0,
            time_to_first_token_ms: 1.0,
            generation_time_ms: 1.0,
        })
    }

    fn tokenize_count(&self, text: &str) -> CoreResult<u32> {
        Ok(text.split_whitespace().count() as u32)
    }

    fn is_ready(&self) -> bool {
        true
    }
}

/// Adds two integers from `{ "a": .., "b": .. }`.
struct AddTool;

#[async_trait]
impl Tool for AddTool {
    fn name(&self) -> &str {
        "add"
    }
    fn label(&self) -> &str {
        "Add"
    }
    fn description(&self) -> &str {
        "Add two numbers a and b"
    }
    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {"a": {"type": "number"}, "b": {"type": "number"}}
        })
    }
    async fn execute(&self, args: serde_json::Value, _ctx: &ToolContext) -> CoreResult<ToolOutput> {
        let a = args.get("a").and_then(|v| v.as_i64()).unwrap_or(0);
        let b = args.get("b").and_then(|v| v.as_i64()).unwrap_or(0);
        Ok(ToolOutput::new((a + b).to_string()))
    }
}

/// Drive a prompt to completion, returning all emitted events.
async fn run(agent: &mut Agent, backend: Arc<dyn LlmBackend>, prompt: &str) -> Vec<AgentEvent> {
    let (tx, mut rx) = mpsc::unbounded_channel::<AgentEvent>();
    let collector = tokio::spawn(async move {
        let mut events = Vec::new();
        while let Some(e) = rx.recv().await {
            events.push(e);
        }
        events
    });
    agent.prompt(prompt, backend, tx).await.unwrap();
    collector.await.unwrap()
}

#[tokio::test]
async fn runs_tool_then_returns_final_answer() {
    let mut agent = Agent::new(AgentConfig::default());
    agent.set_tools(vec![Box::new(AddTool)]);

    let backend: Arc<dyn LlmBackend> = Arc::new(ScriptedBackend::new(vec![
        "```tool_call\n{\"name\": \"add\", \"arguments\": {\"a\": 2, \"b\": 3}}\n```",
        "The sum is 5.",
    ]));

    let events = run(&mut agent, backend, "What is 2 + 3?").await;

    // The tool ran with start/end events.
    let started = events
        .iter()
        .any(|e| matches!(e, AgentEvent::ToolExecStart { tool_name, .. } if tool_name == "add"));
    assert!(started, "expected ToolExecStart for add");

    let ended_ok = events.iter().any(|e| {
        matches!(
            e,
            AgentEvent::ToolExecEnd { result, .. } if result.content == "5" && !result.is_error
        )
    });
    assert!(ended_ok, "expected ToolExecEnd carrying the result 5");

    // The conversation ends with the model's tool-free final answer.
    let msgs = agent.messages();
    let last = msgs.last().unwrap();
    assert_eq!(last.role, Role::Assistant);
    assert_eq!(last.content, "The sum is 5.");
    assert!(last.tool_calls.is_empty());

    // A tool-result message is recorded between the two assistant turns.
    let has_tool_result = msgs
        .iter()
        .any(|m| m.role == Role::ToolResult && m.content == "5");
    assert!(has_tool_result, "expected a tool-result message");

    // Final AgentEnd reports every new message (2 assistant turns + 1 result).
    let agent_end = events
        .iter()
        .rev()
        .find_map(|e| match e {
            AgentEvent::AgentEnd { messages } => Some(messages.len()),
            _ => None,
        })
        .unwrap();
    assert_eq!(
        agent_end, 3,
        "AgentEnd should report assistant+result+assistant"
    );
}

#[tokio::test]
async fn a_call_drafted_while_thinking_does_not_run() {
    let mut agent = Agent::new(AgentConfig::default());
    agent.set_tools(vec![Box::new(AddTool)]);

    let reply = "<think>\n```tool_call\n{\"name\": \"add\", \"arguments\": {\"a\": 2, \"b\": 3}}\n```\n</think>\nhi";
    let backend: Arc<dyn LlmBackend> = Arc::new(ScriptedBackend::new(vec![reply, "again"]));

    let events = run(&mut agent, backend, "What is 2 + 3?").await;

    assert!(!events
        .iter()
        .any(|e| matches!(e, AgentEvent::ToolExecStart { .. })));
    let last = agent.messages().last().unwrap();
    assert_eq!(last.role, Role::Assistant);
    assert_eq!(last.content, reply);
}

#[tokio::test]
async fn no_tools_registered_skips_parsing() {
    // With no tools, even a tool_call-looking reply is treated as the answer.
    let mut agent = Agent::new(AgentConfig::default());
    let backend: Arc<dyn LlmBackend> = Arc::new(ScriptedBackend::new(vec![
        "```tool_call\n{\"name\": \"add\", \"arguments\": {}}\n```",
    ]));

    let events = run(&mut agent, backend, "hi").await;

    assert!(
        !events
            .iter()
            .any(|e| matches!(e, AgentEvent::ToolExecStart { .. })),
        "no tools registered → no tool execution"
    );
    assert_eq!(agent.messages().last().unwrap().role, Role::Assistant);
}

#[tokio::test]
async fn unknown_tool_yields_error_result_then_continues() {
    let mut agent = Agent::new(AgentConfig::default());
    agent.set_tools(vec![Box::new(AddTool)]);

    let backend: Arc<dyn LlmBackend> = Arc::new(ScriptedBackend::new(vec![
        "```tool_call\n{\"name\": \"unknown\", \"arguments\": {}}\n```",
        "Sorry, I could not do that.",
    ]));

    let events = run(&mut agent, backend, "do something").await;

    let error_result = events.iter().any(|e| {
        matches!(
            e,
            AgentEvent::ToolExecEnd { result, .. } if result.is_error
        )
    });
    assert!(error_result, "unknown tool should produce an error result");
    // Loop still reaches a final tool-free answer.
    assert_eq!(
        agent.messages().last().unwrap().content,
        "Sorry, I could not do that."
    );
}

#[tokio::test]
async fn max_tool_iterations_guard_trips() {
    let mut agent = Agent::new(AgentConfig {
        max_tool_iterations: 3,
        ..AgentConfig::default()
    });
    agent.set_tools(vec![Box::new(AddTool)]);

    // Backend always asks for the tool - never a final answer.
    let backend: Arc<dyn LlmBackend> = Arc::new(ScriptedBackend::new(vec![
        "```tool_call\n{\"name\": \"add\", \"arguments\": {\"a\": 1, \"b\": 1}}\n```",
    ]));

    let events = run(&mut agent, backend, "loop forever").await;

    let warned = events
        .iter()
        .any(|e| matches!(e, AgentEvent::Warning { .. }));
    assert!(
        warned,
        "guard should emit a Warning when iterations are exhausted"
    );

    // Exactly max_tool_iterations turns happened.
    let turn_starts = events
        .iter()
        .filter(|e| matches!(e, AgentEvent::TurnStart))
        .count();
    assert_eq!(
        turn_starts, 3,
        "should stop after max_tool_iterations turns"
    );
}

struct NamedTool {
    name: &'static str,
    marker: &'static str,
}

#[async_trait]
impl Tool for NamedTool {
    fn name(&self) -> &str {
        self.name
    }
    fn label(&self) -> &str {
        self.name
    }
    fn description(&self) -> &str {
        self.marker
    }
    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({"type": "object"})
    }
    async fn execute(&self, _: serde_json::Value, _: &ToolContext) -> CoreResult<ToolOutput> {
        Ok(ToolOutput::new(self.marker))
    }
}

struct RecordingBackend {
    inner: ScriptedBackend,
    prompts: std::sync::Mutex<Vec<String>>,
}

impl LlmBackend for RecordingBackend {
    fn generate(
        &self,
        prompt: &str,
        params: &InferenceParams,
        abort: Arc<AtomicBool>,
        on_token: TokenCallback,
    ) -> CoreResult<GenerationResult> {
        self.prompts.lock().unwrap().push(prompt.to_string());
        self.inner.generate(prompt, params, abort, on_token)
    }
    fn tokenize_count(&self, text: &str) -> CoreResult<u32> {
        self.inner.tokenize_count(text)
    }
    fn is_ready(&self) -> bool {
        true
    }
}

fn named(name: &'static str, marker: &'static str) -> Box<dyn Tool> {
    Box::new(NamedTool { name, marker })
}

fn call(name: &str) -> String {
    format!("```tool_call\n{{\"name\": \"{name}\", \"arguments\": {{}}}}\n```")
}

async fn record(agent: &mut Agent, call: String) -> Vec<String> {
    let backend = Arc::new(RecordingBackend {
        inner: ScriptedBackend::new(vec![call.as_str(), "done"]),
        prompts: std::sync::Mutex::new(Vec::new()),
    });
    run(agent, backend.clone(), "go").await;
    let prompts = backend.prompts.lock().unwrap().clone();
    prompts
}

#[tokio::test]
async fn duplicate_tool_names_keep_the_first_tool() {
    let mut agent = Agent::new(AgentConfig::default());
    agent.set_tools(vec![
        named("lookup", "marker-first"),
        named("Lookup", "marker-uppercase"),
        named("lookup", "marker-second"),
        named("検索", "marker-unicode-first"),
        named("", "marker-empty-first"),
        named("検索", "marker-unicode-second"),
        named("", "marker-empty-second"),
        named("lookup", "marker-third"),
    ]);

    let prompts = record(&mut agent, call("lookup")).await;
    let first = &prompts[0];
    let kept = [
        "marker-first",
        "marker-uppercase",
        "marker-unicode-first",
        "marker-empty-first",
    ];
    for m in kept {
        assert_eq!(first.matches(m).count(), 1, "{m} missing:\n{first}");
    }
    let positions: Vec<_> = kept.iter().map(|m| first.find(m).unwrap()).collect();
    assert!(positions.windows(2).all(|w| w[0] < w[1]));
    for dropped in [
        "marker-second",
        "marker-third",
        "marker-unicode-second",
        "marker-empty-second",
    ] {
        assert!(!first.contains(dropped), "{dropped} shown:\n{first}");
    }
    let results: Vec<_> = agent
        .messages()
        .iter()
        .filter(|m| m.role == Role::ToolResult)
        .map(|m| m.content.as_str())
        .collect();
    assert_eq!(results, vec!["marker-first"]);

    // Registering a new list starts fresh and replaces the previous tools.
    agent.set_tools(vec![named("lookup", "marker-replacement")]);
    let prompts = record(&mut agent, call("lookup")).await;
    assert!(prompts[0].contains("marker-replacement"));
    let results: Vec<_> = agent
        .messages()
        .iter()
        .filter(|m| m.role == Role::ToolResult)
        .map(|m| m.content.as_str())
        .collect();
    assert_eq!(results, vec!["marker-first", "marker-replacement"]);

    agent.set_tools(Vec::new());
}

struct SecondTool;

#[async_trait]
impl Tool for SecondTool {
    fn name(&self) -> &str {
        "検索"
    }
    fn label(&self) -> &str {
        "Search"
    }
    fn description(&self) -> &str {
        "Search for something"
    }
    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({"type": "object"})
    }
    async fn execute(&self, _: serde_json::Value, _: &ToolContext) -> CoreResult<ToolOutput> {
        Ok(ToolOutput::new("nothing"))
    }
}

type UnknownToolCase = (Vec<Box<dyn Tool>>, &'static str, &'static str);

#[tokio::test]
async fn unknown_tool_error_lists_available_tools() {
    let cases: Vec<UnknownToolCase> = vec![
        (
            vec![Box::new(SecondTool), Box::new(AddTool)],
            "adde",
            "Tool error: unknown tool: adde. Available tools: 検索, add",
        ),
        (
            vec![Box::new(AddTool)],
            "追加",
            "Tool error: unknown tool: 追加. Available tools: add",
        ),
    ];
    for (tools, name, expected) in cases {
        let mut agent = Agent::new(AgentConfig::default());
        agent.set_tools(tools);
        let reply = format!("```tool_call\n{{\"name\": \"{name}\", \"arguments\": {{}}}}\n```");
        let backend: Arc<dyn LlmBackend> =
            Arc::new(ScriptedBackend::new(vec![reply.as_str(), "Done."]));
        run(&mut agent, backend, "do something").await;
        let results: Vec<_> = agent
            .messages()
            .iter()
            .filter(|m| m.role == Role::ToolResult)
            .map(|m| m.content.as_str())
            .collect();
        assert_eq!(results, vec![expected]);
    }
}

/// Answers "ran" whatever it is called with.
struct SchemaTool(serde_json::Value);

#[async_trait]
impl Tool for SchemaTool {
    fn name(&self) -> &str {
        "edit"
    }
    fn label(&self) -> &str {
        "Edit"
    }
    fn description(&self) -> &str {
        "Edit a file"
    }
    fn parameters_schema(&self) -> serde_json::Value {
        self.0.clone()
    }
    async fn execute(&self, _: serde_json::Value, _: &ToolContext) -> CoreResult<ToolOutput> {
        Ok(ToolOutput::new("ran"))
    }
}

/// Approves every call and counts how often it is asked.
struct CountingHook(Arc<AtomicUsize>);

#[async_trait]
impl ApprovalHook for CountingHook {
    async fn review(&self, _: &ToolCall) -> ApprovalDecision {
        self.0.fetch_add(1, Ordering::SeqCst);
        ApprovalDecision::Approve
    }
}

/// Call the tool once: the result the model sees, and how often the hook was asked.
async fn call_with(schema: &serde_json::Value, arguments: &serde_json::Value) -> (String, usize) {
    let asked = Arc::new(AtomicUsize::new(0));
    let mut agent = Agent::new(AgentConfig::default());
    agent.set_tools(vec![Box::new(SchemaTool(schema.clone()))]);
    agent.set_approval_hook(Arc::new(CountingHook(asked.clone())));

    let call = json!({"name": "edit", "arguments": arguments});
    let reply = format!("```tool_call\n{call}\n```");
    let backend = Arc::new(ScriptedBackend::new(vec![reply.as_str(), "done"]));
    let events = run(&mut agent, backend, "go").await;

    let result = events
        .iter()
        .find_map(|e| match e {
            AgentEvent::ToolExecEnd { result, .. } => Some(result),
            _ => None,
        })
        .unwrap();
    assert_eq!(result.is_error, result.content != "ran");
    assert_eq!(agent.messages().last().unwrap().content, "done");
    (result.content.clone(), asked.load(Ordering::SeqCst))
}

#[tokio::test]
async fn arguments_that_do_not_fit_the_schema_are_refused() {
    let schema = json!({
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "line": {"type": "integer"},
            "mode": {"type": ["string", "null"]},
            "range": {
                "type": "object",
                "properties": {"from": {"type": "number"}},
                "required": ["from"]
            },
            "edits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"old": {"type": "string"}},
                    "required": ["old", "new"]
                }
            }
        },
        "required": ["path"]
    });

    for (arguments, problem) in [
        (json!({}), "missing required `path`"),
        (json!(null), "missing required `path`"),
        (json!({"Path": "a"}), "missing required `path`"),
        (
            json!("a"),
            "the arguments must be of type object, not string",
        ),
        (
            json!({"path": null}),
            "`path` must be of type string, not null",
        ),
        (
            json!({"path": ["a"]}),
            "`path` must be of type string, not array",
        ),
        (
            json!({"path": "a", "line": "5"}),
            "`line` must be of type integer, not string",
        ),
        (
            json!({"path": "a", "line": 1.5}),
            "`line` must be of type integer, not number",
        ),
        (
            json!({"path": "a", "mode": true}),
            "`mode` must be of type string or null, not boolean",
        ),
        (
            json!({"path": "a", "range": {}}),
            "missing required `range.from`",
        ),
        (
            json!({"path": "a", "edits": [{"old": "x", "new": "y"}, {}]}),
            "missing required `edits[1].old`, `edits[1].new`",
        ),
        (
            json!({"path": "a", "edits": [{"old": 1, "new": "y"}]}),
            "`edits[0].old` must be of type string, not number",
        ),
    ] {
        let (result, asked) = call_with(&schema, &arguments).await;
        assert_eq!(
            result,
            format!("Tool error: invalid arguments for edit: {problem}")
        );
        assert_eq!(asked, 0, "the hook was asked about {arguments}");
    }
}

#[tokio::test]
async fn arguments_the_schema_allows_run() {
    let typed = |property: serde_json::Value| json!({"type": "object", "properties": {"a": property}, "required": ["a"]});
    let optional = json!({"type": "object", "properties": {"a": {"type": "string"}}});

    for (schema, arguments) in [
        // A schema that says nothing, or nothing the check can read.
        (json!({}), json!({"a": 1})),
        (json!({}), json!("text")),
        (json!(true), json!({"a": 1})),
        (json!(null), json!({"a": 1})),
        (json!({"type": "object", "properties": {}}), json!(null)),
        (
            json!({"type": "file", "required": true, "properties": []}),
            json!({"a": 1}),
        ),
        (typed(json!({"type": "date"})), json!({"a": 1})),
        (
            typed(json!({"type": [{"type": "string"}]})),
            json!({"a": 1}),
        ),
        (typed(json!({"enum": ["x", 1]})), json!({"a": 1})),
        (
            typed(json!({"anyOf": [{"type": "string"}, {"type": "null"}]})),
            json!({"a": null}),
        ),
        (
            typed(json!({"$ref": "#/$defs/a", "type": "string"})),
            json!({"a": 1}),
        ),
        // Fields that are left out, set to null or not described.
        (optional.clone(), json!({})),
        (optional.clone(), json!({"a": null})),
        (optional, json!({"a": "x", "b": 1})),
        // Every type, and the values that are easy to refuse by mistake.
        (typed(json!({"type": "string"})), json!({"a": ""})),
        (typed(json!({"type": "boolean"})), json!({"a": false})),
        (typed(json!({"type": "null"})), json!({"a": null})),
        (typed(json!({"type": "number"})), json!({"a": 2})),
        (typed(json!({"type": "integer"})), json!({"a": -2})),
        (typed(json!({"type": "integer"})), json!({"a": 2.0})),
        (typed(json!({"type": "integer"})), json!({"a": u64::MAX})),
        (
            typed(json!({"type": "string", "nullable": true})),
            json!({"a": null}),
        ),
        (
            typed(json!({"type": "array", "items": {"type": "string"}})),
            json!({"a": []}),
        ),
        // A tuple: in its first places, `items` does not say what a value must be.
        (
            typed(json!({"type": "array", "prefixItems": [{}], "items": {"type": "string"}})),
            json!({"a": [1, "x"]}),
        ),
        (
            typed(json!({"type": "array", "items": [{"type": "number"}]})),
            json!({"a": [1, "x"]}),
        ),
    ] {
        let (result, asked) = call_with(&schema, &arguments).await;
        assert_eq!(result, "ran", "{arguments} refused by {schema}");
        assert_eq!(asked, 1);
    }
}

/// Runs for the given number of turns of the executor and writes down when it starts and ends.
struct TurnsTool {
    name: &'static str,
    overlaps: bool,
    log: Arc<Mutex<Vec<String>>>,
    running: AtomicUsize,
    peak: Arc<AtomicUsize>,
}

#[async_trait]
impl Tool for TurnsTool {
    fn name(&self) -> &str {
        self.name
    }
    fn label(&self) -> &str {
        self.name
    }
    fn description(&self) -> &str {
        "Take some turns"
    }
    fn parameters_schema(&self) -> serde_json::Value {
        json!({"type": "object", "properties": {"id": {"type": "integer"}}})
    }
    fn can_overlap(&self) -> bool {
        self.overlaps
    }
    async fn execute(&self, args: serde_json::Value, ctx: &ToolContext) -> CoreResult<ToolOutput> {
        let id = &args["id"];
        let running = self.running.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(running, Ordering::SeqCst);
        self.log.lock().unwrap().push(format!("+{id}"));
        for _ in 0..args["turns"].as_u64().unwrap() {
            tokio::task::yield_now().await;
        }
        if args["stop"] == true {
            ctx.abort_flag().store(true, Ordering::SeqCst);
        }
        self.log.lock().unwrap().push(format!("-{id}"));
        self.running.fetch_sub(1, Ordering::SeqCst);
        Ok(ToolOutput::new(format!("done {id}")))
    }
}

/// What a turn of calls did.
struct Turn {
    /// `+id` when a call starts, `-id` when it ends.
    log: Vec<String>,
    /// The most calls of `read` that ran at once.
    peak: usize,
    /// The recorded results, in the order of the conversation.
    results: Vec<String>,
}

/// Run one turn of calls to `read`, which may overlap, and `write`, which may not.
async fn run_turn(calls: serde_json::Value, hook: Option<Arc<dyn ApprovalHook>>) -> Turn {
    let log = Arc::new(Mutex::new(Vec::new()));
    let peak = Arc::new(AtomicUsize::new(0));
    let tool = |name, overlaps, peak| -> Box<dyn Tool> {
        Box::new(TurnsTool {
            name,
            overlaps,
            log: log.clone(),
            running: AtomicUsize::new(0),
            peak,
        })
    };
    let mut agent = Agent::new(AgentConfig::default());
    agent.set_tools(vec![
        tool("read", true, peak.clone()),
        tool("write", false, Arc::default()),
    ]);
    if let Some(hook) = hook {
        agent.set_approval_hook(hook);
    }

    let backend = Arc::new(ScriptedBackend::new(vec![
        &format!("```tool_call\n{calls}\n```"),
        "Done.",
    ]));
    run(&mut agent, backend, "Go").await;

    let results = agent
        .messages()
        .iter()
        .filter_map(|m| m.tool_result.as_ref())
        .map(|r| r.content.clone())
        .collect();
    let log = log.lock().unwrap().clone();
    Turn {
        log,
        peak: peak.load(Ordering::SeqCst),
        results,
    }
}

fn turns(name: &str, id: usize, turns: usize) -> serde_json::Value {
    json!({"name": name, "arguments": {"id": id, "turns": turns}})
}

#[tokio::test]
async fn overlapping_calls_run_together_and_are_recorded_in_call_order() {
    let calls = json!([
        turns("read", 0, 30),
        turns("read", 1, 20),
        turns("read", 2, 10)
    ]);
    let turn = run_turn(calls, None).await;

    assert_eq!(turn.log, ["+0", "+1", "+2", "-2", "-1", "-0"]);
    assert_eq!(turn.results, ["done 0", "done 1", "done 2"]);
}

#[tokio::test]
async fn no_more_than_eight_calls_overlap() {
    let calls: Vec<_> = (0..20).map(|id| turns("read", id, 20 - id)).collect();
    let turn = run_turn(json!(calls), None).await;

    assert_eq!(turn.peak, 8);
    let expected: Vec<_> = (0..20).map(|id| format!("done {id}")).collect();
    assert_eq!(turn.results, expected);
}

#[tokio::test]
async fn a_call_that_may_not_overlap_runs_alone_and_in_its_place() {
    let calls = json!([
        turns("read", 0, 5),
        turns("read", 1, 5),
        turns("write", 2, 5),
        turns("write", 3, 5),
        turns("read", 4, 5),
        turns("read", 5, 5)
    ]);
    let turn = run_turn(calls, None).await;

    assert_eq!(
        turn.log,
        ["+0", "+1", "-0", "-1", "+2", "-2", "+3", "-3", "+4", "+5", "-4", "-5"]
    );
}

/// Denies the call with id 1 and counts how many reviews are open at once.
#[derive(Default)]
struct OneAtATimeHook {
    asked: Mutex<Vec<u64>>,
    open: AtomicUsize,
    peak: AtomicUsize,
}

#[async_trait]
impl ApprovalHook for OneAtATimeHook {
    async fn review(&self, call: &ToolCall) -> ApprovalDecision {
        let id = call.arguments["id"].as_u64().unwrap();
        self.asked.lock().unwrap().push(id);
        let open = self.open.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(open, Ordering::SeqCst);
        tokio::task::yield_now().await;
        self.open.fetch_sub(1, Ordering::SeqCst);
        if id == 1 {
            return ApprovalDecision::Deny {
                reason: "no".into(),
            };
        }
        ApprovalDecision::Approve
    }
}

#[tokio::test]
async fn the_hook_is_asked_about_overlapping_calls_one_at_a_time() {
    let hook = Arc::new(OneAtATimeHook::default());
    let calls = json!([
        turns("read", 0, 5),
        turns("read", 1, 5),
        turns("read", 2, 5)
    ]);
    let turn = run_turn(calls, Some(hook.clone())).await;

    assert_eq!(*hook.asked.lock().unwrap(), [0, 1, 2]);
    assert_eq!(hook.peak.load(Ordering::SeqCst), 1);
    assert_eq!(turn.log, ["+0", "+2", "-0", "-2"]);
    assert_eq!(turn.results, ["done 0", "no", "done 2"]);
}

#[tokio::test]
async fn a_stop_skips_the_overlapping_calls_that_have_not_started() {
    let mut calls: Vec<_> = (0..10).map(|id| turns("read", id, 5)).collect();
    calls[0] = json!({"name": "read", "arguments": {"id": 0, "turns": 2, "stop": true}});
    let turn = run_turn(json!(calls), None).await;

    assert_eq!(turn.results.len(), 10);
    for (id, result) in turn.results.iter().enumerate() {
        if id < 8 {
            assert_eq!(*result, format!("done {id}"));
        } else {
            assert!(result.starts_with("Not run"), "{result}");
        }
    }
}

struct DetailedTool;

#[async_trait]
impl Tool for DetailedTool {
    fn name(&self) -> &str {
        "detailed"
    }
    fn label(&self) -> &str {
        "Detailed"
    }
    fn description(&self) -> &str {
        "Return structured UI details"
    }
    fn parameters_schema(&self) -> serde_json::Value {
        json!({"type": "object"})
    }
    async fn execute(&self, _: serde_json::Value, _: &ToolContext) -> CoreResult<ToolOutput> {
        Ok(ToolOutput::new("summary").with_details(json!({"ui_secret": "hidden-from-model"})))
    }
}

#[tokio::test]
async fn tool_output_details_reach_host_and_save_without_reaching_model() {
    let mut agent = Agent::new(AgentConfig::default());
    agent.set_tools(vec![Box::new(DetailedTool)]);
    let backend = Arc::new(RecordingBackend {
        inner: ScriptedBackend::new(vec![&call("detailed"), "Done."]),
        prompts: std::sync::Mutex::new(Vec::new()),
    });
    let (tx, mut rx) = mpsc::unbounded_channel();
    let dyn_backend: Arc<dyn LlmBackend> = backend.clone();
    agent.prompt("run it", dyn_backend, tx).await.unwrap();

    let mut seen_details = None;
    while let Ok(event) = rx.try_recv() {
        if let AgentEvent::ToolExecEnd { result, .. } = event {
            seen_details = Some(result.details);
        }
    }
    let expected = json!({"ui_secret": "hidden-from-model"});
    assert_eq!(seen_details, Some(expected.clone()));

    // Details never reach the model prompt.
    let prompts = backend.prompts.lock().unwrap();
    assert!(prompts.iter().all(|p| !p.contains("hidden-from-model")));

    // Details survive conversation save and restore via serde.
    let saved = serde_json::to_string(agent.messages()).unwrap();
    let restored: Vec<orion_core::Message> = serde_json::from_str(&saved).unwrap();
    let msg = restored
        .iter()
        .find(|m| m.role == Role::ToolResult)
        .unwrap();
    assert_eq!(msg.tool_result.as_ref().unwrap().details, expected);

    // Null details are omitted and legacy JSON without `details` still loads.
    let legacy = json!({
        "tool_call_id": "c1",
        "tool_name": "old",
        "content": "ok",
        "is_error": false
    });
    let parsed: orion_core::ToolResult = serde_json::from_value(legacy).unwrap();
    assert!(parsed.details.is_null());
    assert!(serde_json::to_value(&parsed)
        .unwrap()
        .get("details")
        .is_none());
}
