//! Tests for the pre-execute approval hook.
#![cfg(feature = "tools")]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use orion_core::{
    Agent, AgentConfig, AgentEvent, ApprovalDecision, ApprovalHook, CoreResult, GenerationResult,
    InferenceParams, LlmBackend, Role, TokenCallback, Tool, ToolCall, ToolContext, ToolOutput,
};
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
            stop_reason: None,
        })
    }

    fn tokenize_count(&self, text: &str) -> CoreResult<u32> {
        Ok(text.split_whitespace().count() as u32)
    }

    fn is_ready(&self) -> bool {
        true
    }
}

/// A tool that records how many times it actually executed.
struct CountingTool {
    name: String,
    runs: Arc<AtomicUsize>,
}

#[async_trait]
impl Tool for CountingTool {
    fn name(&self) -> &str {
        &self.name
    }
    fn label(&self) -> &str {
        "Counting"
    }
    fn description(&self) -> &str {
        "Records that it ran"
    }
    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object", "properties": {} })
    }
    async fn execute(
        &self,
        _args: serde_json::Value,
        _ctx: &ToolContext,
    ) -> CoreResult<ToolOutput> {
        self.runs.fetch_add(1, Ordering::SeqCst);
        Ok(ToolOutput::new("ran"))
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

fn call_block(name: &str) -> String {
    format!("```tool_call\n{{\"name\": \"{name}\", \"arguments\": {{}}}}\n```")
}

/// Approves everything - behaviour must match having no hook at all.
struct ApproveAll;

#[async_trait]
impl ApprovalHook for ApproveAll {
    async fn review(&self, _call: &ToolCall) -> ApprovalDecision {
        ApprovalDecision::Approve
    }
}

/// Denies any call whose tool name is in the block list.
struct DenyNamed {
    blocked: Vec<String>,
}

#[async_trait]
impl ApprovalHook for DenyNamed {
    async fn review(&self, call: &ToolCall) -> ApprovalDecision {
        if self.blocked.iter().any(|n| n == &call.name) {
            ApprovalDecision::Deny {
                reason: format!("{} is not permitted", call.name),
            }
        } else {
            ApprovalDecision::Approve
        }
    }
}

#[tokio::test]
async fn approve_runs_the_tool() {
    let runs = Arc::new(AtomicUsize::new(0));
    let mut agent = Agent::new(AgentConfig::default());
    agent.set_tools(vec![Box::new(CountingTool {
        name: "act".into(),
        runs: runs.clone(),
    })]);
    agent.set_approval_hook(Arc::new(ApproveAll));

    let backend: Arc<dyn LlmBackend> =
        Arc::new(ScriptedBackend::new(vec![&call_block("act"), "done"]));

    let events = run(&mut agent, backend, "go").await;

    assert_eq!(runs.load(Ordering::SeqCst), 1, "approved tool should run");
    assert!(
        events
            .iter()
            .any(|e| matches!(e, AgentEvent::ToolExecEnd { .. })),
        "approved call emits ToolExecEnd"
    );
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, AgentEvent::ToolDenied { .. })),
        "approved call emits no ToolDenied"
    );
}

#[tokio::test]
async fn deny_skips_execution_and_feeds_the_model() {
    let runs = Arc::new(AtomicUsize::new(0));
    let mut agent = Agent::new(AgentConfig::default());
    agent.set_tools(vec![Box::new(CountingTool {
        name: "act".into(),
        runs: runs.clone(),
    })]);
    agent.set_approval_hook(Arc::new(DenyNamed {
        blocked: vec!["act".into()],
    }));

    let backend: Arc<dyn LlmBackend> = Arc::new(ScriptedBackend::new(vec![
        &call_block("act"),
        "Understood, I will not do that.",
    ]));

    let events = run(&mut agent, backend, "go").await;

    // The tool never executed.
    assert_eq!(runs.load(Ordering::SeqCst), 0, "denied tool must not run");

    // A ToolDenied event fired, and no ToolExecStart/End for the call.
    let denied = events.iter().any(|e| {
        matches!(e, AgentEvent::ToolDenied { tool_name, reason, .. }
            if tool_name == "act" && reason.contains("not permitted"))
    });
    assert!(denied, "expected a ToolDenied event");
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, AgentEvent::ToolExecStart { .. })),
        "denied call must not emit ToolExecStart"
    );

    // The denial is recorded as an error tool result the model can see.
    let refusal = agent.messages().iter().find(|m| m.role == Role::ToolResult);
    let refusal = refusal.expect("a tool-result message should be recorded for the denial");
    assert!(refusal.content.contains("not permitted"));
    assert!(refusal.tool_result.as_ref().unwrap().is_error);

    // The loop continued to a final answer rather than aborting.
    assert_eq!(
        agent.messages().last().unwrap().content,
        "Understood, I will not do that."
    );
}

#[tokio::test]
async fn mixed_decisions_in_one_turn() {
    let ok_runs = Arc::new(AtomicUsize::new(0));
    let no_runs = Arc::new(AtomicUsize::new(0));
    let mut agent = Agent::new(AgentConfig::default());
    agent.set_tools(vec![
        Box::new(CountingTool {
            name: "allow".into(),
            runs: ok_runs.clone(),
        }),
        Box::new(CountingTool {
            name: "block".into(),
            runs: no_runs.clone(),
        }),
    ]);
    agent.set_approval_hook(Arc::new(DenyNamed {
        blocked: vec!["block".into()],
    }));

    // One assistant turn requesting both tools, as a JSON array.
    let both = "```tool_call\n[{\"name\": \"allow\", \"arguments\": {}}, \
                {\"name\": \"block\", \"arguments\": {}}]\n```";
    let backend: Arc<dyn LlmBackend> = Arc::new(ScriptedBackend::new(vec![both, "all handled"]));

    let events = run(&mut agent, backend, "do both").await;

    assert_eq!(ok_runs.load(Ordering::SeqCst), 1, "allowed tool ran");
    assert_eq!(
        no_runs.load(Ordering::SeqCst),
        0,
        "blocked tool did not run"
    );

    // Exactly one execution and exactly one denial were reported.
    let exec_ends = events
        .iter()
        .filter(|e| matches!(e, AgentEvent::ToolExecEnd { tool_name, .. } if tool_name == "allow"))
        .count();
    let denials = events
        .iter()
        .filter(|e| matches!(e, AgentEvent::ToolDenied { tool_name, .. } if tool_name == "block"))
        .count();
    assert_eq!(exec_ends, 1);
    assert_eq!(denials, 1);

    // Both calls produced a tool-result message (one real, one refusal).
    let results = agent
        .messages()
        .iter()
        .filter(|m| m.role == Role::ToolResult)
        .count();
    assert_eq!(results, 2);
}

/// A hook with a genuine `.await` suspension point before it decides.
struct AwaitingHook {
    polled: Arc<AtomicUsize>,
}

#[async_trait]
impl ApprovalHook for AwaitingHook {
    async fn review(&self, _call: &ToolCall) -> ApprovalDecision {
        // Yield repeatedly so the future is suspended and resumed by the
        // executor before it returns a decision.
        for _ in 0..3 {
            self.polled.fetch_add(1, Ordering::SeqCst);
            tokio::task::yield_now().await;
        }
        ApprovalDecision::Approve
    }
}

#[tokio::test]
async fn async_hook_that_awaits_is_driven_to_completion() {
    let runs = Arc::new(AtomicUsize::new(0));
    let polled = Arc::new(AtomicUsize::new(0));
    let mut agent = Agent::new(AgentConfig::default());
    agent.set_tools(vec![Box::new(CountingTool {
        name: "act".into(),
        runs: runs.clone(),
    })]);
    agent.set_approval_hook(Arc::new(AwaitingHook {
        polled: polled.clone(),
    }));

    let backend: Arc<dyn LlmBackend> =
        Arc::new(ScriptedBackend::new(vec![&call_block("act"), "done"]));

    run(&mut agent, backend, "go").await;

    assert_eq!(
        polled.load(Ordering::SeqCst),
        3,
        "hook awaited before deciding"
    );
    assert_eq!(
        runs.load(Ordering::SeqCst),
        1,
        "approved tool ran after awaiting"
    );
}

/// A tool that stops the run it is called from.
struct StoppingTool;

#[async_trait]
impl Tool for StoppingTool {
    fn name(&self) -> &str {
        "stop"
    }
    fn label(&self) -> &str {
        "Stop"
    }
    fn description(&self) -> &str {
        "Stops the run"
    }
    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object", "properties": {} })
    }
    async fn execute(&self, _args: serde_json::Value, ctx: &ToolContext) -> CoreResult<ToolOutput> {
        ctx.abort_flag().store(true, Ordering::SeqCst);
        Ok(ToolOutput::new("stopped"))
    }
}

/// Approves everything, counting how often it is asked, and can stop the run while asked.
struct AskedHook {
    asked: Arc<AtomicUsize>,
    stop: Option<Arc<AtomicBool>>,
}

#[async_trait]
impl ApprovalHook for AskedHook {
    async fn review(&self, _call: &ToolCall) -> ApprovalDecision {
        self.asked.fetch_add(1, Ordering::SeqCst);
        if let Some(stop) = &self.stop {
            stop.store(true, Ordering::SeqCst);
        }
        ApprovalDecision::Approve
    }
}

#[tokio::test]
async fn a_stop_skips_the_calls_that_have_not_started() {
    let (runs, asked) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let mut agent = Agent::new(AgentConfig::default());
    agent.set_tools(vec![
        Box::new(StoppingTool),
        Box::new(CountingTool {
            name: "act".into(),
            runs: runs.clone(),
        }),
    ]);
    agent.set_approval_hook(Arc::new(AskedHook {
        asked: asked.clone(),
        stop: None,
    }));
    let calls = [call_block("stop"), call_block("act"), call_block("act")].join("\n");
    let backend: Arc<dyn LlmBackend> =
        Arc::new(ScriptedBackend::new(vec![&calls, "done", "unexpected"]));

    let events = run(&mut agent, backend.clone(), "go").await;

    assert_eq!(
        runs.load(Ordering::SeqCst),
        0,
        "no call after the stop runs"
    );
    assert_eq!(asked.load(Ordering::SeqCst), 1, "nor is anybody asked");
    let results: Vec<_> = agent
        .messages()
        .iter()
        .filter_map(|m| m.tool_result.as_ref())
        .collect();
    let calls = &agent.messages()[1].tool_calls;
    assert_eq!(calls.len(), 3);
    assert!(
        calls
            .iter()
            .map(|c| &c.id)
            .eq(results.iter().map(|r| &r.tool_call_id)),
        "every call has its result"
    );
    assert!(!results[0].is_error);
    for skipped in &results[1..] {
        assert!(skipped.is_error && skipped.content.starts_with("Not run"));
    }
    let started = events
        .iter()
        .filter(|e| matches!(e, AgentEvent::ToolExecStart { .. }))
        .count();
    assert_eq!(started, 1);

    // The conversation goes on, with nothing left to settle.
    let events = run(&mut agent, backend, "and now?").await;
    assert!(!events
        .iter()
        .any(|e| matches!(e, AgentEvent::Warning { .. })));
    assert_eq!(agent.messages().last().unwrap().content, "done");
}

#[tokio::test]
async fn a_stop_while_the_hook_is_asked_skips_the_call() {
    let runs = Arc::new(AtomicUsize::new(0));
    let mut agent = Agent::new(AgentConfig::default());
    agent.set_tools(vec![Box::new(CountingTool {
        name: "act".into(),
        runs: runs.clone(),
    })]);
    agent.set_approval_hook(Arc::new(AskedHook {
        asked: Arc::new(AtomicUsize::new(0)),
        stop: Some(agent.abort_flag()),
    }));
    let backend: Arc<dyn LlmBackend> =
        Arc::new(ScriptedBackend::new(vec![&call_block("act"), "unexpected"]));

    run(&mut agent, backend, "go").await;

    assert_eq!(
        runs.load(Ordering::SeqCst),
        0,
        "the approved call never runs"
    );
    let last = agent.messages().last().unwrap();
    let result = last.tool_result.as_ref().expect("the call has a result");
    assert!(result.is_error && result.content.starts_with("Not run"));
}
