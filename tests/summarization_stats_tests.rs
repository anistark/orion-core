//! Verifies statistics for completed history summarization without real inference.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

#[cfg(feature = "chat-backend")]
use async_trait::async_trait;
#[cfg(feature = "chat-backend")]
use orion_core::ChatBackend;
use orion_core::{
    Agent, AgentConfig, AgentEvent, Backend, ContextConfig, CoreResult, GenerationResult,
    InferenceParams, LlmBackend, Message, PruneStrategy, TokenCallback,
};
use serde_json::{json, Value};
use tokio::sync::mpsc;

#[derive(Default)]
struct StatsBackend {
    calls: AtomicUsize,
    empty_first: bool,
}

impl StatsBackend {
    fn reply(&self, mut on_token: TokenCallback) -> GenerationResult {
        let first = self.calls.fetch_add(1, Ordering::SeqCst) == 0;
        let generation = if first {
            GenerationResult {
                text: if self.empty_first {
                    "   "
                } else {
                    "Short summary"
                }
                .into(),
                tokens_generated: 4,
                prompt_tokens: 11,
                tokens_per_sec: 2.5,
                time_to_first_token_ms: 3.25,
                generation_time_ms: 9.5,
            }
        } else {
            GenerationResult {
                text: "Ordinary reply".into(),
                tokens_generated: 3,
                prompt_tokens: 19,
                tokens_per_sec: 4.5,
                time_to_first_token_ms: 6.0,
                generation_time_ms: 20.0,
            }
        };
        on_token(
            &generation.text,
            generation.tokens_generated,
            generation.tokens_per_sec,
        );
        generation
    }
}

impl LlmBackend for StatsBackend {
    fn generate(
        &self,
        _prompt: &str,
        _params: &InferenceParams,
        _abort: Arc<AtomicBool>,
        on_token: TokenCallback,
    ) -> CoreResult<GenerationResult> {
        Ok(self.reply(on_token))
    }

    fn tokenize_count(&self, text: &str) -> CoreResult<u32> {
        Ok(text.split_whitespace().count() as u32)
    }
}

#[cfg(feature = "chat-backend")]
#[async_trait]
impl ChatBackend for StatsBackend {
    async fn chat(
        &self,
        _system: &str,
        _messages: &[Message],
        _params: &InferenceParams,
        _abort: Arc<AtomicBool>,
        on_token: TokenCallback,
    ) -> CoreResult<GenerationResult> {
        Ok(self.reply(on_token))
    }

    fn tokenize_count(&self, text: &str) -> u32 {
        text.split_whitespace().count() as u32
    }
}

fn agent_with_history(overflow: bool) -> Agent {
    let mut agent = Agent::new(AgentConfig {
        context_config: ContextConfig {
            max_context_tokens: 90,
            max_response_tokens: 20,
            prune_strategy: PruneStrategy::Summarize,
        },
        ..Default::default()
    });
    if overflow {
        agent.replace_messages(
            (0..10)
                .flat_map(|i| {
                    [
                        Message::user(
                            format!("old-u{i}"),
                            "user message number carrying several extra words here",
                        ),
                        Message::assistant(
                            format!("old-a{i}"),
                            "assistant reply number carrying several extra words here",
                        ),
                    ]
                })
                .collect(),
        );
    }
    agent
}

async fn run(agent: &mut Agent, backend: Backend) -> Vec<Value> {
    let (tx, mut rx) = mpsc::unbounded_channel::<AgentEvent>();
    agent.prompt("latest question", backend, tx).await.unwrap();
    let mut events = Vec::new();
    while let Ok(event) = rx.try_recv() {
        events.push(serde_json::to_value(event).unwrap());
    }
    events
}

fn stats(events: &[Value], kind: &str) -> Vec<Value> {
    events
        .iter()
        .filter(|e| e["type"] == kind)
        .cloned()
        .collect()
}

async fn assert_summarization(backend: Backend, mock: Arc<StatsBackend>) {
    let mut agent = agent_with_history(true);
    let original_count = agent.messages().len();
    let events = run(&mut agent, backend).await;
    let remaining = agent
        .messages()
        .iter()
        .filter(|m| m.id.starts_with("old-"))
        .count();
    let removed = original_count - remaining;
    assert!(removed > 0);
    assert_eq!(mock.calls.load(Ordering::SeqCst), 2);
    assert_eq!(agent.messages().last().unwrap().content, "Ordinary reply");
    assert_eq!(stats(&events, "warning").len(), 1);
    assert_eq!(
        stats(&events, "summarization_stats"),
        [json!({
            "type": "summarization_stats", "messages_summarized": removed,
            "tokens_generated": 4, "prompt_tokens": 11, "tokens_per_sec": 2.5,
            "time_to_first_token_ms": 3.25, "generation_time_ms": 9.5
        })]
    );
    assert_eq!(
        stats(&events, "generation_stats"),
        [json!({
            "type": "generation_stats", "tokens_generated": 3, "prompt_tokens": 19,
            "tokens_per_sec": 4.5, "time_to_first_token_ms": 6.0, "generation_time_ms": 20.0
        })]
    );
    assert_eq!(events.last().unwrap()["type"], "agent_end");
    let kinds: Vec<_> = events
        .iter()
        .filter_map(|e| e["type"].as_str())
        .filter(|s| s.ends_with("_stats"))
        .collect();
    assert_eq!(kinds, ["summarization_stats", "generation_stats"]);
}

#[tokio::test]
async fn prompt_backend_reports_the_summarization_cost_separately() {
    let mock = Arc::new(StatsBackend::default());
    assert_summarization(Backend::Prompt(mock.clone()), mock).await;
}

#[cfg(feature = "chat-backend")]
#[tokio::test]
async fn chat_backend_reports_the_summarization_cost_separately() {
    let mock = Arc::new(StatsBackend::default());
    assert_summarization(Backend::Chat(mock.clone()), mock).await;
}

#[tokio::test]
async fn no_summarization_stats_without_an_actual_fold() {
    for (overflow, empty_first, expected_calls) in [(false, false, 1), (true, true, 2)] {
        let mut agent = agent_with_history(overflow);
        let mock = Arc::new(StatsBackend {
            empty_first,
            ..Default::default()
        });
        let events = run(&mut agent, Backend::Prompt(mock.clone())).await;
        assert_eq!(mock.calls.load(Ordering::SeqCst), expected_calls);
        assert_eq!(stats(&events, "generation_stats").len(), 1);
        assert!(stats(&events, "summarization_stats").is_empty());
        assert!(agent.messages().iter().all(|m| !m.pinned));
    }
}
