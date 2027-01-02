//! Demonstrate a tool that returns a pending placeholder and delivers its real result
//! later through the inbox before calling `resume`, with no model or network needed.
//!
//! `cargo run --example long_running`

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use orion_core::{
    Agent, AgentConfig, AgentEvent, CoreError, CoreResult, GenerationResult, Inbox,
    InferenceParams, LlmBackend, Role, TokenCallback, Tool, ToolContext, ToolOutput,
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
            0 => "```tool_call\n{\"name\":\"start_job\",\"arguments\":{}}\n```",
            1 => "Started the job. I will follow up once it finishes.",
            2 => "The background job completed: report ready.",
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
        })
    }
}

struct StartJob {
    inbox: Inbox,
}

#[async_trait]
impl Tool for StartJob {
    fn name(&self) -> &str {
        "start_job"
    }

    fn label(&self) -> &str {
        "Start job"
    }

    fn description(&self) -> &str {
        "Start a slow background job that resolves through the inbox"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {}
        })
    }

    async fn execute(&self, _args: Value, ctx: &ToolContext) -> CoreResult<ToolOutput> {
        let call_id = ctx.call_id().to_string();
        let inbox = self.inbox.clone();
        // Simulate background work completing shortly after the placeholder is returned.
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            inbox.resolve(call_id, "report ready");
        });
        Ok(ToolOutput::pending("Job queued in the background."))
    }
}

async fn run_and_print(
    run: impl std::future::Future<Output = CoreResult<()>>,
    mut rx: mpsc::UnboundedReceiver<AgentEvent>,
) -> CoreResult<()> {
    let consumer = tokio::spawn(async move {
        while let Some(event) = rx.recv().await {
            match event {
                AgentEvent::ToolExecEnd {
                    tool_name, result, ..
                } => {
                    println!("[tool] {tool_name} -> {}", result.content);
                }
                AgentEvent::MessageEnd { message, .. }
                    if matches!(message.role, Role::Assistant) =>
                {
                    println!("[assistant] {}", message.content);
                }
                _ => {}
            }
        }
    });
    let result = run.await;
    consumer.await.expect("event consumer");
    result
}

#[tokio::main]
async fn main() -> CoreResult<()> {
    let mut agent = Agent::new(AgentConfig::default());
    let inbox = agent.inbox();
    agent.set_tools(vec![Box::new(StartJob { inbox })]);

    let backend: Arc<dyn LlmBackend> = Arc::new(MockBackend::default());

    let (tx, rx) = mpsc::unbounded_channel();
    run_and_print(
        agent.prompt("Generate the report.", backend.clone(), tx),
        rx,
    )
    .await?;

    // Wait for the background task to resolve the pending call in the inbox, then resume.
    tokio::time::sleep(std::time::Duration::from_millis(120)).await;
    let (tx, rx) = mpsc::unbounded_channel();
    run_and_print(agent.resume(backend, tx), rx).await?;
    Ok(())
}
