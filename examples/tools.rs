//! Run one approved tool call and one denied call, without a model or network.
//!
//! `cargo run --example tools`

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use orion_core::{
    Agent, AgentConfig, AgentEvent, ApprovalDecision, ApprovalHook, CoreError, CoreResult,
    GenerationResult, InferenceParams, LlmBackend, Role, TokenCallback, Tool, ToolCall,
    ToolContext, ToolOutput,
};
use serde_json::{json, Value};
use tokio::sync::mpsc;

#[derive(Default)]
struct MockBackend(AtomicUsize);

impl LlmBackend for MockBackend {
    fn generate(
        &self,
        _prompt: &str,
        _params: &InferenceParams,
        abort: Arc<AtomicBool>,
        mut on_token: TokenCallback,
    ) -> CoreResult<GenerationResult> {
        if abort.load(Ordering::Relaxed) {
            return Err(CoreError::Aborted);
        }
        let reply = match self.0.fetch_add(1, Ordering::Relaxed) {
            0 => "```tool_call\n{\"name\":\"uppercase\",\"arguments\":{\"text\":\"hello\"}}\n```",
            1 => {
                "```tool_call\n{\"name\":\"uppercase\",\"arguments\":{\"text\":\"too long\"}}\n```"
            }
            2 => "HELLO. The second call was not approved.",
            _ => return Err(CoreError::Backend("Mock script exhausted".into())),
        };
        let tokens = reply.split_whitespace().count() as u32;
        on_token(reply, tokens, 1.0);
        Ok(GenerationResult {
            text: reply.into(),
            tokens_generated: tokens,
            prompt_tokens: 0,
            tokens_per_sec: 1.0,
            time_to_first_token_ms: 0.0,
            generation_time_ms: 0.0,
            stop_reason: None,
        })
    }
}

struct UppercaseTool(Arc<AtomicUsize>);

#[async_trait]
impl Tool for UppercaseTool {
    fn name(&self) -> &str {
        "uppercase"
    }

    fn label(&self) -> &str {
        "Uppercase"
    }

    fn description(&self) -> &str {
        "Convert text to uppercase"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"]
        })
    }

    async fn execute(&self, args: Value, _ctx: &ToolContext) -> CoreResult<ToolOutput> {
        let text = args["text"]
            .as_str()
            .ok_or_else(|| CoreError::Tool("text must be a string".into()))?;
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(ToolOutput::new(text.to_uppercase()))
    }
}

// The host's example policy permits short strings only.
struct ShortTextOnly;

#[async_trait]
impl ApprovalHook for ShortTextOnly {
    async fn review(&self, call: &ToolCall) -> ApprovalDecision {
        if call.name == "uppercase"
            && call.arguments["text"]
                .as_str()
                .is_some_and(|text| text.chars().count() <= 5)
        {
            ApprovalDecision::Approve
        } else {
            ApprovalDecision::Deny {
                reason: "Only uppercase of at most five characters is allowed".into(),
            }
        }
    }
}

#[tokio::main]
async fn main() -> CoreResult<()> {
    let mut agent = Agent::new(AgentConfig::default());
    let executions = Arc::new(AtomicUsize::new(0));
    agent.set_tools(vec![Box::new(UppercaseTool(executions.clone()))]);
    agent.set_approval_hook(Arc::new(ShortTextOnly));

    let backend: Arc<dyn LlmBackend> = Arc::new(MockBackend::default());
    let (tx, mut rx) = mpsc::unbounded_channel::<AgentEvent>();
    let consumer = tokio::spawn(async move {
        let (mut approved, mut denied) = (0, 0);
        while let Some(event) = rx.recv().await {
            match event {
                AgentEvent::ToolExecStart {
                    tool_name, args, ..
                } => println!("Executing {tool_name}: {args}"),
                AgentEvent::ToolExecEnd { result, .. } => {
                    println!("Result: {}", result.content);
                    if !result.is_error {
                        approved += 1;
                    }
                }
                AgentEvent::ToolDenied {
                    tool_name, reason, ..
                } => {
                    println!("Denied {tool_name}: {reason}");
                    denied += 1;
                }
                AgentEvent::MessageEnd { message }
                    if message.role == Role::Assistant && message.tool_calls.is_empty() =>
                {
                    println!("Assistant: {}", message.content);
                }
                _ => {}
            }
        }
        (approved, denied)
    });

    agent
        .prompt("Uppercase hello and too long.", backend, tx)
        .await?;
    let (approved, denied) = consumer.await.expect("event consumer panicked");
    assert_eq!((approved, denied), (1, 1));
    assert_eq!(executions.load(Ordering::Relaxed), 1);
    // Denial leaves an error result in the transcript, rather than aborting the run.
    assert_eq!(
        agent
            .messages()
            .iter()
            .filter(|m| m.tool_result.as_ref().is_some_and(|r| r.is_error))
            .count(),
        1
    );
    assert_eq!(agent.messages().last().unwrap().role, Role::Assistant);
    Ok(())
}
