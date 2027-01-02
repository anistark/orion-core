//! Discover a skill with a bundled file, load both via `load_skill`, and answer.
//!
//! `cargo run --example skills --features skills`

use std::fs;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use orion_core::skills::{discover_skills, SkillSet};
use orion_core::{
    Agent, AgentConfig, AgentEvent, CoreError, CoreResult, GenerationResult, InferenceParams,
    LlmBackend, Role, TokenCallback,
};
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
            0 => "```tool_call\n{\"name\":\"load_skill\",\"arguments\":{\"name\":\"uv\"}}\n```",
            1 => concat!(
                "```tool_call\n",
                "{\"name\":\"load_skill\",\"arguments\":{\"name\":\"uv\",\"file\":\"tips.md\"}}\n",
                "```",
            ),
            2 => "Run `uv sync` to install deps; pass `--frozen` in CI.",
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

#[tokio::main]
async fn main() -> CoreResult<()> {
    let dir = tempfile::tempdir().expect("tempdir");
    let skill_dir = dir.path().join("uv");
    fs::create_dir_all(&skill_dir).expect("create skill dir");
    fs::write(
        skill_dir.join("SKILL.md"),
        "---\nname: uv\ndescription: Manage Python projects with uv.\n---\n\nRun `uv sync`.\n",
    )
    .expect("write SKILL.md");
    fs::write(skill_dir.join("tips.md"), "Use `--frozen` in CI.\n").expect("write tips.md");

    let skills = SkillSet::new(discover_skills(dir.path(), &[]));
    let system_prompt = format!(
        "Be brief.\n\n{}",
        skills.system_section().expect("skill section")
    );
    let mut agent = Agent::new(AgentConfig {
        system_prompt,
        ..AgentConfig::default()
    });
    agent.set_tools(vec![Box::new(skills.tool())]);

    let backend: Arc<dyn LlmBackend> = Arc::new(MockBackend::default());
    let (tx, mut rx) = mpsc::unbounded_channel();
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

    let res = agent.prompt("How do I install deps?", backend, tx).await;
    consumer.await.expect("event consumer");
    res
}
