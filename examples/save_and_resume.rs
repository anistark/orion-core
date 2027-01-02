//! Save a conversation, restore it into a new agent, and resume an unanswered turn.
//!
//! `cargo run --example save_and_resume` needs no model or network.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use orion_core::{
    Agent, AgentConfig, AgentEvent, CoreError, CoreResult, GenerationResult, InferenceParams,
    LlmBackend, Message, TokenCallback,
};
use tempfile::tempdir;
use tokio::sync::mpsc;

struct MockBackend(&'static str);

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
        let tokens = self.0.split_whitespace().count() as u32;
        on_token(self.0, tokens, 0.0);
        Ok(GenerationResult {
            text: self.0.into(),
            tokens_generated: tokens,
            prompt_tokens: 0,
            tokens_per_sec: 0.0,
            time_to_first_token_ms: 0.0,
            generation_time_ms: 0.0,
            stop_reason: None,
        })
    }
}

fn print_messages(messages: &[Message]) {
    for message in messages {
        println!("{:?}: {}", message.role, message.content);
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = AgentConfig::default();
    let mut agent = Agent::new(config.clone());
    let backend: Arc<dyn LlmBackend> = Arc::new(MockBackend("I can remember our conversation."));
    let (tx, _rx) = mpsc::unbounded_channel::<AgentEvent>();
    agent.prompt("Can you remember this?", backend, tx).await?;

    // A host can persist a user turn before generating its answer.
    let mut messages = agent.messages().to_vec();
    messages.push(Message::user(
        "host-follow-up",
        "What did I ask you to remember?",
    ));
    println!("Before saving (with unanswered user message):");
    print_messages(&messages);

    let scratch = tempdir()?;
    let path = scratch.path().join("conversation.json");
    serde_json::to_writer_pretty(std::fs::File::create(&path)?, &messages)?;
    drop(agent);

    let mut restored = Agent::new(config);
    let loaded: Vec<Message> = serde_json::from_reader(std::fs::File::open(&path)?)?;
    restored.replace_messages(loaded);
    assert_eq!(restored.messages(), messages);
    assert!(restored.needs_reply());

    println!("After restoring (before reply):");
    print_messages(restored.messages());

    if restored.needs_reply() {
        let backend: Arc<dyn LlmBackend> =
            Arc::new(MockBackend("You asked me to remember our conversation."));
        let (tx, _rx) = mpsc::unbounded_channel::<AgentEvent>();
        restored.resume(backend, tx).await?;
    }

    assert!(!restored.needs_reply());
    assert_eq!(restored.messages().len(), messages.len() + 1);
    assert_eq!(&restored.messages()[..messages.len()], messages);

    println!("After resuming:");
    print_messages(restored.messages());
    Ok(())
}
