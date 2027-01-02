//! Asking an unreachable backend again (`Agent::set_retry_policy`).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use orion_core::{
    Agent, AgentConfig, AgentEvent, CoreError, CoreResult, GenerationResult, InferenceParams,
    LlmBackend, RetryPolicy, TokenCallback,
};
use tokio::sync::mpsc;

/// Fails its first `failures` generations, then answers "Hi!".
struct FlakyBackend {
    failures: usize,
    error: fn() -> CoreError,
    /// Streamed before each failure.
    partial: Option<&'static str>,
    calls: AtomicUsize,
}

impl FlakyBackend {
    fn new(failures: usize) -> Self {
        Self {
            failures,
            error: || CoreError::BackendUnreachable("connection refused".into()),
            partial: None,
            calls: AtomicUsize::new(0),
        }
    }

    fn answer(&self, mut on_token: TokenCallback) -> CoreResult<GenerationResult> {
        if self.calls.fetch_add(1, Ordering::SeqCst) < self.failures {
            if let Some(partial) = self.partial {
                on_token(partial, 1, 1.0);
            }
            return Err((self.error)());
        }
        on_token("Hi!", 1, 1.0);
        Ok(GenerationResult {
            text: "Hi!".into(),
            tokens_generated: 1,
            prompt_tokens: 1,
            tokens_per_sec: 1.0,
            time_to_first_token_ms: 1.0,
            generation_time_ms: 1.0,
            stop_reason: None,
        })
    }
}

impl LlmBackend for FlakyBackend {
    fn generate(
        &self,
        _prompt: &str,
        _params: &InferenceParams,
        _abort: Arc<AtomicBool>,
        on_token: TokenCallback,
    ) -> CoreResult<GenerationResult> {
        self.answer(on_token)
    }
}

#[cfg(feature = "chat-backend")]
#[async_trait::async_trait]
impl orion_core::ChatBackend for FlakyBackend {
    async fn chat(
        &self,
        _system: &str,
        _messages: &[orion_core::Message],
        _params: &InferenceParams,
        _abort: Arc<AtomicBool>,
        on_token: TokenCallback,
    ) -> CoreResult<GenerationResult> {
        self.answer(on_token)
    }
}

fn agent(attempts: u32) -> Agent {
    let mut agent = Agent::new(AgentConfig::default());
    agent.set_retry_policy(RetryPolicy::new(attempts).with_delay(Duration::from_millis(1)));
    agent
}

/// What one run showed its host.
#[derive(Debug, Default, PartialEq)]
struct Seen {
    text: String,
    warnings: usize,
    errors: usize,
}

async fn run(agent: &mut Agent, backend: impl Into<orion_core::Backend>) -> Seen {
    let (tx, mut rx) = mpsc::unbounded_channel();
    agent.prompt("Hello", backend, tx).await.unwrap();
    let mut seen = Seen::default();
    while let Some(event) = rx.recv().await {
        match event {
            AgentEvent::MessageDelta { delta, .. } => seen.text.push_str(&delta),
            AgentEvent::Warning { .. } => seen.warnings += 1,
            AgentEvent::Error { .. } => seen.errors += 1,
            _ => {}
        }
    }
    seen
}

fn seen(text: &str, warnings: usize, errors: usize) -> Seen {
    Seen {
        text: text.into(),
        warnings,
        errors,
    }
}

#[tokio::test]
async fn a_backend_that_comes_back_in_time_completes_the_run() {
    let backend = Arc::new(FlakyBackend::new(2));
    let prompt: Arc<dyn LlmBackend> = backend.clone();
    let mut agent = agent(3);

    assert_eq!(run(&mut agent, prompt).await, seen("Hi!", 2, 0));
    assert_eq!(backend.calls.load(Ordering::SeqCst), 3);
    assert_eq!(agent.messages().last().unwrap().content, "Hi!");
}

#[cfg(feature = "chat-backend")]
#[tokio::test]
async fn a_chat_backend_is_asked_again_too() {
    let backend: Arc<dyn orion_core::ChatBackend> = Arc::new(FlakyBackend::new(2));

    assert_eq!(run(&mut agent(3), backend).await, seen("Hi!", 2, 0));
}

#[tokio::test]
async fn the_last_failure_ends_the_run() {
    let backend = Arc::new(FlakyBackend::new(5));
    let prompt: Arc<dyn LlmBackend> = backend.clone();

    assert_eq!(run(&mut agent(3), prompt).await, seen("", 2, 1));
    assert_eq!(backend.calls.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn a_reply_that_has_started_is_not_asked_for_again() {
    let backend = Arc::new(FlakyBackend {
        partial: Some("H"),
        ..FlakyBackend::new(1)
    });
    let prompt: Arc<dyn LlmBackend> = backend.clone();

    assert_eq!(run(&mut agent(3), prompt).await, seen("H", 0, 1));
    assert_eq!(backend.calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn an_endpoint_that_answers_with_an_error_is_not_asked_again() {
    let backend = Arc::new(FlakyBackend {
        error: || CoreError::Backend("endpoint returned HTTP 401".into()),
        ..FlakyBackend::new(1)
    });
    let prompt: Arc<dyn LlmBackend> = backend.clone();

    assert_eq!(run(&mut agent(3), prompt).await, seen("", 0, 1));
    assert_eq!(backend.calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn without_a_policy_the_first_failure_ends_the_run() {
    let backend = Arc::new(FlakyBackend::new(1));
    let prompt: Arc<dyn LlmBackend> = backend.clone();
    let mut agent = Agent::new(AgentConfig::default());

    assert_eq!(run(&mut agent, prompt).await, seen("", 0, 1));
    assert_eq!(backend.calls.load(Ordering::SeqCst), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn an_abort_ends_the_wait() {
    let backend = Arc::new(FlakyBackend::new(1));
    let prompt: Arc<dyn LlmBackend> = backend.clone();
    let mut agent = Agent::new(AgentConfig::default());
    agent.set_retry_policy(
        RetryPolicy::new(2)
            .with_delay(Duration::from_secs(60))
            .with_max_delay(Duration::from_secs(60)),
    );
    let abort = agent.abort_flag();
    let (tx, mut rx) = mpsc::unbounded_channel();

    let start = Instant::now();
    let host = tokio::spawn(async move {
        let mut errors = 0;
        while let Some(event) = rx.recv().await {
            match event {
                AgentEvent::Warning { .. } => abort.store(true, Ordering::Relaxed),
                AgentEvent::Error { .. } => errors += 1,
                _ => {}
            }
        }
        errors
    });
    agent.prompt("Hello", prompt, tx).await.unwrap();

    assert_eq!(host.await.unwrap(), 0);
    assert_eq!(backend.calls.load(Ordering::SeqCst), 1);
    assert!(start.elapsed() < Duration::from_secs(20));
}
