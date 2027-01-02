#[cfg(feature = "tools")]
use std::future::{poll_fn, Future};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
#[cfg(feature = "tools")]
use std::task::Poll;
use std::time::{Duration, Instant};

#[cfg(feature = "tools")]
use async_trait::async_trait;
use log;
use tokio::sync::mpsc;

use crate::backend::{Backend, GenerationResult, InferenceParams, TokenCallback};
use crate::context::{plan_prune, prepare_context, ContextConfig, PreparedContext, PruneStrategy};
use crate::error::{CoreError, CoreResult};
use crate::events::AgentEvent;
use crate::inbox::{Inbound, Inbox};
use crate::messages::{Message, Role, ToolCall};
use crate::retry::RetryPolicy;
use crate::template::{ChatMLTemplate, ChatTemplate};
use crate::tools::{parse_tool_calls, ToolSchema};
#[cfg(feature = "tools")]
use crate::{
    messages::ToolResult,
    tools::{check_arguments, Tool, ToolContext, ToolOutput},
};

/// Prefix marking an agent-generated conversation summary (see the `Summarize`
/// prune strategy). Used to recognise and consolidate prior summaries.
const SUMMARY_MARKER: &str = "[Summary of earlier conversation]";

/// Token budget for a summarization pass.
const SUMMARY_MAX_TOKENS: u32 = 320;

/// The frame a summarization pass runs under.
const SUMMARY_SYSTEM: &str = "You summarize conversations faithfully and concisely.";

/// The result recorded for a call the run never finished, found when a saved
/// conversation is picked up again.
const INTERRUPTED: &str = "The run stopped before this call finished, so it has no result. \
     It may or may not have taken effect.";

/// The result recorded for a call that had not started when the run was stopped.
#[cfg(feature = "tools")]
const SKIPPED: &str = "Not run: the run was stopped before this call started.";

/// The most tool calls that run at the same time.
#[cfg(feature = "tools")]
const MAX_OVERLAPPING: usize = 8;

/// How often a wait before a retry looks at the abort flag, which cannot be awaited.
const ABORT_POLL: Duration = Duration::from_millis(50);

/// Agent configuration.
#[derive(Debug, Clone)]
pub struct AgentConfig {
    /// System prompt prepended to every formatted conversation.
    pub system_prompt: String,
    /// Sampling / inference parameters passed to the backend.
    pub inference_params: InferenceParams,
    /// Context-window management settings.
    pub context_config: ContextConfig,
    /// Maximum LLM↔tool round-trips in one run (`prompt` or `resume`) before the agent
    /// stops and emits a warning. Guards against tool loops that never produce
    /// a final answer.
    pub max_tool_iterations: usize,
    /// End the run when a turn leaves tool calls pending, rather than letting the model
    /// answer around them.
    ///
    /// Off by default: the model reads each pending call's placeholder and carries on,
    /// usually telling the user the work is under way. On, the run emits
    /// [`AgentEvent::Paused`] and ends after such a turn, unless the inbox already holds
    /// something to go on. Deliver the results through [`Agent::inbox`] and call
    /// [`Agent::resume`] to continue.
    pub pause_on_pending: bool,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            system_prompt: "You are a helpful assistant.".to_string(),
            inference_params: InferenceParams::default(),
            context_config: ContextConfig::default(),
            max_tool_iterations: 8,
            pause_on_pending: false,
        }
    }
}

/// Decision returned by an [`ApprovalHook`] for a single tool call.
#[cfg(feature = "tools")]
#[derive(Debug, Clone)]
pub enum ApprovalDecision {
    /// Run the tool call as normal.
    Approve,
    /// Skip execution. The `reason` is fed back to the model as an error tool
    /// result so it can adapt, and reported via [`AgentEvent::ToolDenied`].
    Deny {
        /// Human-readable explanation of why the call was refused.
        reason: String,
    },
}

/// Authorizes tool calls before they run.
///
/// When a hook is installed via [`Agent::set_approval_hook`], the agent consults
/// it once for every parsed tool call - on each tool-loop iteration, for each
/// call in a multi-call turn - after parsing and immediately before execution.
/// This is the point at which a host can sandbox, gate, or interactively confirm
/// tool use (e.g. "the model wants to run `delete_file` - allow?").
/// It is not asked about a call whose arguments do not fit the tool's schema.
/// For calls that may overlap ([`Tool::can_overlap`]), it is asked about each
/// of them, one at a time, before the first one starts.
///
/// The hook receives the parsed call (name + arguments) exactly as the tool
/// would. It is `async` and may block for as long as it needs - including
/// awaiting a human decision - so it is never wrapped in an internal timeout.
///
/// A [`Deny`](ApprovalDecision::Deny) does not abort the run: the refusal is
/// appended as an error tool result and the loop continues so the model can
/// react. To stop the whole run, use [`Agent::abort`].
///
/// ```
/// use std::sync::Arc;
/// use async_trait::async_trait;
/// use orion_core::{ApprovalDecision, ApprovalHook, ToolCall};
///
/// /// Confirms destructive tools, approves everything else.
/// struct ConfirmDestructive;
///
/// #[async_trait]
/// impl ApprovalHook for ConfirmDestructive {
///     async fn review(&self, call: &ToolCall) -> ApprovalDecision {
///         if call.name.starts_with("delete_") {
///             ApprovalDecision::Deny {
///                 reason: format!("{} needs confirmation before it can run", call.name),
///             }
///         } else {
///             ApprovalDecision::Approve
///         }
///     }
/// }
///
/// // agent.set_approval_hook(Arc::new(ConfirmDestructive));
/// # let _hook: Arc<dyn ApprovalHook> = Arc::new(ConfirmDestructive);
/// ```
#[cfg(feature = "tools")]
#[async_trait]
pub trait ApprovalHook: Send + Sync {
    /// Review a parsed tool call and decide whether it may execute.
    async fn review(&self, call: &ToolCall) -> ApprovalDecision;
}

/// The agent: manages conversation state, context pipeline, and the
/// prompt → LLM → tool → LLM loop.
///
/// ```
/// use orion_core::{Agent, AgentConfig, ContextConfig, InferenceParams};
///
/// let mut agent = Agent::new(AgentConfig {
///     system_prompt: "You are a coding assistant.".into(),
///     inference_params: InferenceParams {
///         max_tokens: 4096,
///         temperature: 0.4,
///         context_size: 8192,
///         n_threads: 6,
///     },
///     context_config: ContextConfig {
///         max_context_tokens: 8192,
///         max_response_tokens: 4096,
///         ..Default::default()
///     },
///     ..Default::default()
/// });
///
/// // Change settings on the fly.
/// agent.set_system_prompt("You are a pirate.");
/// agent.set_inference_params(InferenceParams { temperature: 1.2, ..Default::default() });
/// agent.clear();
/// ```
pub struct Agent {
    config: AgentConfig,
    messages: Vec<Message>,
    #[cfg(feature = "tools")]
    tools: Vec<Box<dyn Tool>>,
    #[cfg(feature = "tools")]
    approval_hook: Option<Arc<dyn ApprovalHook>>,
    template: Arc<dyn ChatTemplate>,
    retry: Option<RetryPolicy>,
    abort: Arc<AtomicBool>,
    /// The abort flag is a parent's, lent for a child run, and is not this agent's to clear.
    abort_lent: bool,
    inbox: Inbox,
    msg_counter: u64,
}

impl Agent {
    /// Create an agent with the given config and the default ChatML template.
    pub fn new(config: AgentConfig) -> Self {
        Self::with_template(config, Arc::new(ChatMLTemplate))
    }

    /// Create an agent with an explicit chat template.
    pub fn with_template(config: AgentConfig, template: Arc<dyn ChatTemplate>) -> Self {
        log::debug!(
            "Agent created: system_prompt_len={}, max_ctx={}, max_resp={}, template={}",
            config.system_prompt.len(),
            config.context_config.max_context_tokens,
            config.context_config.max_response_tokens,
            template.name(),
        );
        Self {
            config,
            messages: Vec::new(),
            #[cfg(feature = "tools")]
            tools: Vec::new(),
            #[cfg(feature = "tools")]
            approval_hook: None,
            template,
            retry: None,
            abort: Arc::new(AtomicBool::new(false)),
            abort_lent: false,
            inbox: Inbox::default(),
            msg_counter: 0,
        }
    }

    /// The current conversation messages, in order.
    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    /// The agent's current configuration.
    pub fn config(&self) -> &AgentConfig {
        &self.config
    }

    /// The chat template currently in use.
    pub fn template(&self) -> &dyn ChatTemplate {
        self.template.as_ref()
    }

    /// Replace the system prompt used for subsequent prompts.
    pub fn set_system_prompt(&mut self, prompt: impl Into<String>) {
        let prompt = prompt.into();
        log::debug!("Agent system prompt updated: len={}", prompt.len());
        self.config.system_prompt = prompt;
    }

    /// Replace the inference parameters used for subsequent generations.
    pub fn set_inference_params(&mut self, params: InferenceParams) {
        log::debug!(
            "Agent inference params: max_tokens={}, temp={}, ctx={}, threads={}",
            params.max_tokens,
            params.temperature,
            params.context_size,
            params.n_threads,
        );
        self.config.inference_params = params;
    }

    /// Replace the context-management configuration.
    pub fn set_context_config(&mut self, config: ContextConfig) {
        log::debug!(
            "Agent context config: max_ctx={}, max_resp={}",
            config.max_context_tokens,
            config.max_response_tokens,
        );
        self.config.context_config = config;
    }

    /// Select the strategy used when the conversation overflows the budget.
    pub fn set_prune_strategy(&mut self, strategy: PruneStrategy) {
        log::debug!("Agent prune strategy: {strategy:?}");
        self.config.context_config.prune_strategy = strategy;
    }

    /// Pin or unpin a message by id. Pinned messages always survive context
    /// pruning. Returns whether a message with that id was found.
    pub fn set_pinned(&mut self, message_id: &str, pinned: bool) -> bool {
        match self.messages.iter_mut().find(|m| m.id == message_id) {
            Some(msg) => {
                msg.pinned = pinned;
                log::debug!("Agent message {message_id} pinned={pinned}");
                true
            }
            None => {
                log::warn!("set_pinned: message {message_id} not found");
                false
            }
        }
    }

    /// Ask an unreachable backend again, as `policy` says, before a run gives up on it.
    ///
    /// Each retry is reported as an [`AgentEvent::Warning`]. An abort ends the wait for the
    /// next one. Without a policy, which is the default, the first failure ends the run.
    ///
    /// The wait is Tokio's, so the runtime needs its time driver (`enable_time`).
    /// `Runtime::new` and `#[tokio::main]` turn it on.
    pub fn set_retry_policy(&mut self, policy: RetryPolicy) {
        log::debug!("Agent retry policy: {policy:?}");
        self.retry = Some(policy);
    }

    /// Swap the chat template at runtime (e.g. after detecting the model family).
    pub fn set_template(&mut self, template: Arc<dyn ChatTemplate>) {
        log::debug!("Agent template updated: {}", template.name());
        self.template = template;
    }

    /// Register the tools the agent may invoke during a prompt.
    ///
    /// When several tools share a name, only the first is kept and the others are
    /// dropped with a `log::warn!` naming each dropped tool. Names are compared
    /// exactly, and the remaining tools keep their original order.
    ///
    /// Available only with the `tools` feature (enabled by default).
    #[cfg(feature = "tools")]
    pub fn set_tools(&mut self, tools: Vec<Box<dyn Tool>>) {
        let mut names = std::collections::HashSet::new();
        let tools: Vec<Box<dyn Tool>> = tools
            .into_iter()
            .filter(|t| {
                let fresh = names.insert(t.name().to_string());
                if !fresh {
                    log::warn!("skipping duplicate tool '{}'", t.name());
                }
                fresh
            })
            .collect();
        log::debug!("Agent tools set: count={}", tools.len());
        self.tools = tools;
    }

    /// Install a hook consulted before every tool call executes.
    ///
    /// See [`ApprovalHook`] for the exact semantics. With no hook installed the
    /// tool loop behaves exactly as it did before - every call runs immediately.
    ///
    /// Available only with the `tools` feature (enabled by default).
    #[cfg(feature = "tools")]
    pub fn set_approval_hook(&mut self, hook: Arc<dyn ApprovalHook>) {
        log::debug!("Agent approval hook installed");
        self.approval_hook = Some(hook);
    }

    /// Clear the conversation history and any queued items in the agent's inbox.
    ///
    /// Existing [`Inbox`] handles remain usable: items pushed after clearing are read
    /// by the next run as usual.
    pub fn clear(&mut self) {
        let count = self.messages.len();
        self.messages.clear();
        self.inbox.clear();
        log::debug!("Agent conversation cleared: {count} messages removed and inbox emptied");
    }

    /// Replace the entire conversation (e.g. when restoring a saved session).
    ///
    /// Advances the internal id counter past any restored `msg-N` ids so newly
    /// generated ids don't collide with restored ones.
    pub fn replace_messages(&mut self, messages: Vec<Message>) {
        log::debug!("Agent messages replaced: count={}", messages.len());
        // Advance the id counter past any `msg-N` ids in the loaded set so
        // newly generated ids don't collide with restored ones (pins and tool
        // results are addressed by id).
        let max_loaded = messages
            .iter()
            .filter_map(|m| m.id.strip_prefix("msg-"))
            .filter_map(|n| n.parse::<u64>().ok())
            .max()
            .unwrap_or(0);
        self.msg_counter = self.msg_counter.max(max_loaded);
        self.messages = messages;
    }

    /// Request cancellation of an in-flight run.
    ///
    /// The backend stops generating, tools see it through `ToolContext::is_aborted`,
    /// and a child agent started with `ToolContext::run_child` stops too. Tool calls
    /// that have not started are skipped: each gets an error result saying it was not
    /// run, and the approval hook is not asked about it.
    pub fn abort(&self) {
        log::debug!("Agent abort requested");
        self.abort.store(true, Ordering::Relaxed);
    }

    /// Clone of the shared abort flag, for wiring cancellation into a backend or
    /// into work a tool starts. Storing `true` in it is the same as [`abort`](Self::abort).
    pub fn abort_flag(&self) -> Arc<AtomicBool> {
        self.abort.clone()
    }

    /// A handle for reaching this agent from outside its run: messages pushed and
    /// results delivered while it works. See [`Inbox`].
    pub fn inbox(&self) -> Inbox {
        self.inbox.clone()
    }

    /// The tool calls still waiting on a result, oldest first.
    ///
    /// A call is pending from the moment its tool returns a pending output until its
    /// result is read from the inbox. It is worked out from the conversation, so it
    /// survives a save and a [`replace_messages`](Self::replace_messages): after a
    /// restart, this is the list of results the host still owes.
    pub fn pending_calls(&self) -> Vec<ToolCall> {
        let mut waiting: Vec<&str> = Vec::new();
        for result in self.messages.iter().filter_map(|m| m.tool_result.as_ref()) {
            if result.pending {
                waiting.push(&result.tool_call_id);
            } else {
                waiting.retain(|id| *id != result.tool_call_id);
            }
        }

        waiting
            .into_iter()
            .filter_map(|id| {
                self.messages
                    .iter()
                    .flat_map(|m| &m.tool_calls)
                    .find(|call| call.id == id)
                    .cloned()
            })
            .collect()
    }

    /// Whether the conversation ends on something the model has not answered yet: a
    /// user message, a tool result, or a tool call with no result.
    ///
    /// True after a crash mid-run, or after a pause. [`resume`](Self::resume) answers it.
    pub fn needs_reply(&self) -> bool {
        let Some(last) = self.messages.iter().rev().find(|m| m.role != Role::System) else {
            return false;
        };
        match last.role {
            Role::User | Role::ToolResult => true,
            Role::Assistant | Role::ToolCall => !last.tool_calls.is_empty(),
            Role::System => false,
        }
    }

    /// Run on this agent with `flag` as its abort flag, until [`restore_abort`] hands
    /// back the one it had. A lent flag is not cleared when a run starts.
    ///
    /// [`restore_abort`]: Self::restore_abort
    #[cfg(feature = "tools")]
    pub(crate) fn lend_abort(&mut self, flag: Arc<AtomicBool>) -> Arc<AtomicBool> {
        self.abort_lent = true;
        std::mem::replace(&mut self.abort, flag)
    }

    /// Hand back the abort flag [`lend_abort`](Self::lend_abort) replaced.
    #[cfg(feature = "tools")]
    pub(crate) fn restore_abort(&mut self, own: Arc<AtomicBool>) {
        self.abort = own;
        self.abort_lent = false;
    }

    fn reset_abort(&self) {
        if !self.abort_lent {
            self.abort.store(false, Ordering::Relaxed);
        }
    }

    fn next_id(&mut self) -> String {
        self.msg_counter += 1;
        format!("msg-{}", self.msg_counter)
    }

    #[cfg(feature = "tools")]
    fn tool_schemas(&self) -> Vec<ToolSchema> {
        self.tools.iter().map(|t| t.schema()).collect()
    }

    /// Without the `tools` feature there are never any tools to advertise.
    #[cfg(not(feature = "tools"))]
    fn tool_schemas(&self) -> Vec<ToolSchema> {
        Vec::new()
    }

    /// Add a message to the conversation and to the run's output, and announce it.
    fn record(
        &mut self,
        message: Message,
        new_messages: &mut Vec<Message>,
        tx: &mpsc::UnboundedSender<AgentEvent>,
    ) {
        self.messages.push(message.clone());
        new_messages.push(message.clone());
        tx.send(AgentEvent::MessageStart {
            message: message.clone(),
        })
        .ok();
        tx.send(AgentEvent::MessageEnd { message }).ok();
    }

    /// Give every call of the last tool turn that has no result an error one, so a
    /// conversation saved mid-run is well formed again. Such a call is never re-run:
    /// it may have taken effect before the run stopped.
    fn settle_interrupted(
        &mut self,
        new_messages: &mut Vec<Message>,
        tx: &mpsc::UnboundedSender<AgentEvent>,
    ) {
        let Some(at) = self.messages.iter().rposition(|m| !m.tool_calls.is_empty()) else {
            return;
        };
        let answered: Vec<&str> = self.messages[at + 1..]
            .iter()
            .filter_map(|m| m.tool_result.as_ref())
            .map(|r| r.tool_call_id.as_str())
            .collect();
        let unanswered: Vec<ToolCall> = self.messages[at]
            .tool_calls
            .iter()
            .filter(|call| !answered.contains(&call.id.as_str()))
            .cloned()
            .collect();
        if unanswered.is_empty() {
            return;
        }

        for call in &unanswered {
            let result =
                Message::tool_result(self.next_id(), &call.id, &call.name, INTERRUPTED, true);
            self.record(result, new_messages, tx);
        }
        log::warn!(
            "Agent: settled {} interrupted tool call(s)",
            unanswered.len()
        );
        tx.send(AgentEvent::Warning {
            message: format!(
                "{} tool call(s) were interrupted before they finished and were marked failed",
                unanswered.len()
            ),
        })
        .ok();
    }

    /// Read everything waiting in the inbox into the conversation. Answers how many
    /// messages it added.
    fn read_inbox(
        &mut self,
        new_messages: &mut Vec<Message>,
        tx: &mpsc::UnboundedSender<AgentEvent>,
    ) -> usize {
        let mut added = 0;
        for item in self.inbox.take() {
            match item {
                Inbound::Message(text) => {
                    let text = text.trim();
                    if text.is_empty() {
                        continue;
                    }
                    let message = Message::user(self.next_id(), text);
                    self.record(message, new_messages, tx);
                    added += 1;
                }
                Inbound::Result {
                    tool_call_id,
                    content,
                    is_error,
                } => {
                    let Some(call) = self
                        .pending_calls()
                        .into_iter()
                        .find(|call| call.id == tool_call_id)
                    else {
                        log::warn!(
                            "Agent: dropped a result for {tool_call_id}, which is not pending"
                        );
                        tx.send(AgentEvent::Warning {
                            message: format!(
                                "Dropped a result for tool call {tool_call_id}, which is not waiting on one"
                            ),
                        })
                        .ok();
                        continue;
                    };

                    let heading = if is_error {
                        format!("[The earlier {} call failed]", call.name)
                    } else {
                        format!("[Result of the earlier {} call]", call.name)
                    };
                    let mut message = Message::tool_result(
                        self.next_id(),
                        &call.id,
                        &call.name,
                        content,
                        is_error,
                    );
                    message.content = format!("{heading}\n{}", message.content);
                    if let Some(result) = &message.tool_result {
                        tx.send(AgentEvent::ToolResolved {
                            tool_call_id: call.id.clone(),
                            tool_name: call.name.clone(),
                            result: result.clone(),
                        })
                        .ok();
                    }
                    self.record(message, new_messages, tx);
                    added += 1;
                }
            }
        }
        added
    }

    /// Run a prompt through the agent loop.
    ///
    /// Accepts an event sender so the caller can consume events
    /// concurrently while generation is in progress. This enables
    /// real-time token streaming to the UI.
    ///
    /// Flow:
    /// 1. Settles any tool call a saved conversation left without a result, and reads
    ///    whatever is waiting in the [`inbox`](Self::inbox).
    /// 2. Adds the user message.
    /// 3. Generates an assistant response (prune + template + LLM call),
    ///    streaming tokens via `tx`.
    /// 4. If tools are registered and the response contains tool calls, runs
    ///    each tool, appends a tool-result message, and loops back to the LLM.
    ///    The inbox is read again before each of those generations.
    /// 5. Repeats until the model returns a tool-free answer with nothing new in
    ///    the inbox, the `max_tool_iterations` guard trips, or the run pauses on
    ///    pending calls (see [`AgentConfig::pause_on_pending`]).
    /// 6. Emits lifecycle events for every step and updates conversation state.
    pub async fn prompt(
        &mut self,
        text: impl Into<String>,
        backend: impl Into<Backend>,
        tx: mpsc::UnboundedSender<AgentEvent>,
    ) -> CoreResult<()> {
        let backend = backend.into();
        let text = text.into().trim().to_string();
        if text.is_empty() {
            return Err(CoreError::Agent("Empty message".into()));
        }

        self.reset_abort();
        tx.send(AgentEvent::AgentStart).ok();

        let mut new_messages: Vec<Message> = Vec::new();
        self.settle_interrupted(&mut new_messages, &tx);
        self.read_inbox(&mut new_messages, &tx);

        // The prompt's own message is the caller's, so it is announced but not
        // reported back in `AgentEnd`.
        let user_msg = Message::user(self.next_id(), &text);
        self.messages.push(user_msg.clone());
        tx.send(AgentEvent::MessageStart {
            message: user_msg.clone(),
        })
        .ok();
        tx.send(AgentEvent::MessageEnd { message: user_msg }).ok();

        self.run(&backend, &tx, new_messages, true).await
    }

    /// Carry on a conversation without new user text.
    ///
    /// Reads the [`inbox`](Self::inbox) and runs the same loop as
    /// [`prompt`](Self::prompt) from where the conversation stands. This is how a host
    /// lets the model act on a result delivered after its run ended, continues after a
    /// pause, or picks up a conversation it saved and restored with
    /// [`replace_messages`](Self::replace_messages): a tool call left without a result
    /// by a run that never finished is marked failed rather than run again.
    ///
    /// Answers `Err` with no events when there is nothing to do: the inbox is empty and
    /// the conversation is not waiting on a reply (see [`needs_reply`](Self::needs_reply)).
    pub async fn resume(
        &mut self,
        backend: impl Into<Backend>,
        tx: mpsc::UnboundedSender<AgentEvent>,
    ) -> CoreResult<()> {
        if self.inbox.is_empty() && !self.needs_reply() {
            return Err(CoreError::Agent(
                "Nothing to resume: the conversation is not waiting on a reply".into(),
            ));
        }

        let backend = backend.into();
        self.reset_abort();
        tx.send(AgentEvent::AgentStart).ok();

        let mut new_messages: Vec<Message> = Vec::new();
        self.settle_interrupted(&mut new_messages, &tx);
        self.read_inbox(&mut new_messages, &tx);

        // The inbox held only results nobody was waiting on.
        if !self.needs_reply() {
            tx.send(AgentEvent::AgentEnd {
                messages: new_messages,
            })
            .ok();
            return Ok(());
        }

        self.run(&backend, &tx, new_messages, false).await
    }

    /// The loop behind [`prompt`](Self::prompt) and [`resume`](Self::resume), from the
    /// first generation to `AgentEnd`. `fresh` says the last message is a prompt's own
    /// user message, which a failed first generation takes back out.
    async fn run(
        &mut self,
        backend: &Backend,
        tx: &mpsc::UnboundedSender<AgentEvent>,
        mut new_messages: Vec<Message>,
        fresh: bool,
    ) -> CoreResult<()> {
        // Under the Summarize strategy, fold overflowing older turns into a
        // pinned summary before generating (best-effort; no-op otherwise).
        self.compress_if_needed(backend, tx).await;

        #[cfg(feature = "tools")]
        let has_tools = !self.tools.is_empty();
        #[cfg(not(feature = "tools"))]
        let has_tools = false;

        for iteration in 0..self.config.max_tool_iterations {
            if iteration > 0 {
                self.read_inbox(&mut new_messages, tx);
            }
            tx.send(AgentEvent::TurnStart).ok();

            let gen = match self.generate(backend, tx).await {
                Ok(gen) => gen,
                Err(CoreError::Aborted) => {
                    // Aborted mid-generation: record an (empty) assistant turn
                    // so the conversation stays well-formed, then stop.
                    log::info!("Agent::prompt: generation aborted by user");
                    let assistant_msg = Message::assistant(self.next_id(), "");
                    self.messages.push(assistant_msg.clone());
                    new_messages.push(assistant_msg.clone());
                    tx.send(AgentEvent::MessageEnd {
                        message: assistant_msg.clone(),
                    })
                    .ok();
                    tx.send(AgentEvent::TurnEnd {
                        message: assistant_msg,
                        tool_results: vec![],
                    })
                    .ok();
                    tx.send(AgentEvent::AgentEnd {
                        messages: new_messages,
                    })
                    .ok();
                    return Ok(());
                }
                Err(e) => {
                    // Context overflow, backend not ready, generation failure.
                    log::error!("Agent::prompt: generation error: {e}");
                    // On a prompt's first turn, drop the just-added user message so
                    // a retry starts clean. Otherwise the conversation already
                    // carries the run's context; leave it for re-pruning.
                    if fresh && iteration == 0 {
                        self.messages.pop();
                    }
                    tx.send(AgentEvent::Error {
                        message: e.to_string(),
                    })
                    .ok();
                    tx.send(AgentEvent::AgentEnd {
                        messages: new_messages,
                    })
                    .ok();
                    return Ok(());
                }
            };

            log::debug!(
                "Agent::prompt: turn {} → {} tokens, {:.1} t/s, {:.1}ms ttft",
                iteration,
                gen.tokens_generated,
                gen.tokens_per_sec,
                gen.time_to_first_token_ms,
            );

            let mut assistant_msg = Message::assistant(self.next_id(), &gen.text);
            let parsed = if has_tools {
                parse_tool_calls(&gen.text)
            } else {
                Vec::new()
            };
            let tool_calls: Vec<ToolCall> = parsed
                .iter()
                .enumerate()
                .map(|(i, p)| ToolCall {
                    id: format!("{}-call-{}", assistant_msg.id, i + 1),
                    name: p.name.clone(),
                    arguments: p.arguments.clone(),
                })
                .collect();
            assistant_msg.tool_calls = tool_calls.clone();

            self.messages.push(assistant_msg.clone());
            new_messages.push(assistant_msg.clone());

            tx.send(AgentEvent::GenerationStats {
                tokens_generated: gen.tokens_generated,
                prompt_tokens: gen.prompt_tokens,
                tokens_per_sec: gen.tokens_per_sec,
                time_to_first_token_ms: gen.time_to_first_token_ms,
                generation_time_ms: gen.generation_time_ms,
            })
            .ok();
            tx.send(AgentEvent::MessageEnd {
                message: assistant_msg.clone(),
            })
            .ok();

            // No tool calls → this is the final answer, unless something landed in
            // the inbox while it was being written.
            if tool_calls.is_empty() {
                tx.send(AgentEvent::TurnEnd {
                    message: assistant_msg,
                    tool_results: vec![],
                })
                .ok();
                if self.read_inbox(&mut new_messages, tx) > 0 {
                    continue;
                }
                tx.send(AgentEvent::AgentEnd {
                    messages: new_messages,
                })
                .ok();
                return Ok(());
            }

            // Tool calls are present - reachable only with the `tools` feature,
            // since without it `has_tools` is always false (so `tool_calls` is
            // always empty and we returned above).
            #[cfg(feature = "tools")]
            {
                let round = self
                    .run_tool_calls(&tool_calls, assistant_msg, &mut new_messages, tx)
                    .await;
                if round.aborted {
                    tx.send(AgentEvent::AgentEnd {
                        messages: new_messages,
                    })
                    .ok();
                    return Ok(());
                }
                if round.pending && self.config.pause_on_pending && self.inbox.is_empty() {
                    log::info!("Agent::prompt: paused on pending tool calls");
                    tx.send(AgentEvent::Paused {
                        pending: self.pending_calls(),
                    })
                    .ok();
                    tx.send(AgentEvent::AgentEnd {
                        messages: new_messages,
                    })
                    .ok();
                    return Ok(());
                }
                // Otherwise loop back: the LLM now sees the tool results.
            }
        }

        // Exhausted the iteration budget without a tool-free answer.
        log::warn!(
            "Agent::prompt: stopped after {} tool iterations",
            self.config.max_tool_iterations
        );
        tx.send(AgentEvent::Warning {
            message: format!(
                "Stopped after {} tool iterations without a final answer",
                self.config.max_tool_iterations
            ),
        })
        .ok();
        tx.send(AgentEvent::AgentEnd {
            messages: new_messages,
        })
        .ok();
        Ok(())
    }

    /// Execute every tool call from one assistant turn, appending a tool-result
    /// message per call and emitting the matching events, then emit `TurnEnd`.
    /// Neighbouring calls whose tools allow it run together, the others one by one.
    #[cfg(feature = "tools")]
    async fn run_tool_calls(
        &mut self,
        tool_calls: &[ToolCall],
        assistant_msg: Message,
        new_messages: &mut Vec<Message>,
        tx: &mpsc::UnboundedSender<AgentEvent>,
    ) -> ToolRound {
        let mut tool_results: Vec<ToolResult> = Vec::new();
        let mut rest = tool_calls;
        while !rest.is_empty() {
            let overlapping = rest.iter().take_while(|c| self.can_overlap(c)).count();
            let (group, later) = rest.split_at(overlapping.max(1));
            rest = later;

            for result in self.run_group(group, tx).await {
                let mut result_msg = Message::tool_result(
                    self.next_id(),
                    &result.tool_call_id,
                    &result.tool_name,
                    result.content.clone(),
                    result.is_error,
                );
                result_msg.tool_result = Some(result.clone());
                self.record(result_msg, new_messages, tx);
                tool_results.push(result);
            }
        }

        let pending = tool_results.iter().any(|r| r.pending);
        tx.send(AgentEvent::TurnEnd {
            message: assistant_msg,
            tool_results,
        })
        .ok();

        ToolRound {
            aborted: self.abort.load(Ordering::Relaxed),
            pending,
        }
    }

    /// Whether a call's [`Tool`] lets it run beside other calls.
    #[cfg(feature = "tools")]
    fn can_overlap(&self, call: &ToolCall) -> bool {
        self.tools
            .iter()
            .any(|t| t.name() == call.name && t.can_overlap())
    }

    /// Review `calls` one by one, then run them together. Answers their results in call
    /// order.
    #[cfg(feature = "tools")]
    async fn run_group(
        &self,
        calls: &[ToolCall],
        tx: &mpsc::UnboundedSender<AgentEvent>,
    ) -> Vec<ToolResult> {
        let mut runs = Vec::with_capacity(calls.len());
        for call in calls {
            let review = self.review_call(call, tx).await;
            runs.push(self.run_call(call, review, tx));
        }
        join_in_order(runs, MAX_OVERLAPPING).await
    }

    /// Check a call and consult the approval hook (if installed) before touching the tool.
    ///
    /// The hook is not asked about a call whose arguments do not fit the schema. A denial
    /// is turned into an error result the model can see and react to; it never aborts the
    /// loop. Once the run is stopped, nobody is asked any more.
    #[cfg(feature = "tools")]
    async fn review_call(&self, call: &ToolCall, tx: &mpsc::UnboundedSender<AgentEvent>) -> Review {
        if let Err(e) = self.check_call(call) {
            return Review::Invalid(e);
        }
        let Some(hook) = &self.approval_hook else {
            return Review::Run;
        };
        if self.abort.load(Ordering::Relaxed) {
            return Review::Run; // `run_call` skips it
        }
        match hook.review(call).await {
            ApprovalDecision::Approve => Review::Run,
            ApprovalDecision::Deny { reason } => {
                log::info!("Agent::prompt: tool '{}' denied: {reason}", call.name);
                tx.send(AgentEvent::ToolDenied {
                    tool_call_id: call.id.clone(),
                    tool_name: call.name.clone(),
                    reason: reason.clone(),
                })
                .ok();
                Review::Denied(reason)
            }
        }
    }

    /// Run one reviewed call, unless the run was stopped before it starts.
    #[cfg(feature = "tools")]
    async fn run_call(
        &self,
        call: &ToolCall,
        review: Review,
        tx: &mpsc::UnboundedSender<AgentEvent>,
    ) -> ToolResult {
        let result = |content, is_error, pending| ToolResult {
            tool_call_id: call.id.clone(),
            tool_name: call.name.clone(),
            content,
            is_error,
            pending,
        };
        let invalid = match review {
            Review::Denied(reason) => return result(reason, true, false),
            _ if self.abort.load(Ordering::Relaxed) => {
                log::info!("Agent::prompt: tool '{}' skipped: run stopped", call.name);
                return result(SKIPPED.into(), true, false);
            }
            Review::Invalid(e) => Some(e),
            Review::Run => None,
        };

        tx.send(AgentEvent::ToolExecStart {
            tool_call_id: call.id.clone(),
            tool_name: call.name.clone(),
            args: call.arguments.clone(),
        })
        .ok();

        let outcome = match invalid {
            None => self.execute_tool(call, tx).await,
            Some(e) => Err(e),
        };
        let result = match outcome {
            Ok(out) => result(out.content, false, out.pending),
            Err(e) => {
                log::warn!("Agent::prompt: tool '{}' failed: {e}", call.name);
                result(e.to_string(), true, false)
            }
        };

        tx.send(AgentEvent::ToolExecEnd {
            tool_call_id: call.id.clone(),
            tool_name: call.name.clone(),
            result: result.clone(),
        })
        .ok();
        result
    }

    /// Convenience wrapper over [`prompt`](Agent::prompt) that creates the event
    /// channel for you.
    ///
    /// Returns the event receiver plus a future that drives generation. Poll the
    /// future (e.g. with `tokio::join!`) while draining the receiver - the two
    /// run concurrently so tokens stream as they're produced:
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use std::sync::atomic::AtomicBool;
    /// # use orion_core::{Agent, AgentConfig, AgentEvent, CoreResult,
    /// #     GenerationResult, InferenceParams, LlmBackend, TokenCallback};
    /// # struct MockBackend;
    /// # impl LlmBackend for MockBackend {
    /// #     fn generate(&self, _p: &str, _x: &InferenceParams, _a: Arc<AtomicBool>,
    /// #         mut on_token: TokenCallback) -> CoreResult<GenerationResult> {
    /// #         on_token("Hi!", 1, 10.0);
    /// #         Ok(GenerationResult { text: "Hi!".into(), tokens_generated: 1,
    /// #             prompt_tokens: 0, tokens_per_sec: 10.0,
    /// #             time_to_first_token_ms: 1.0, generation_time_ms: 1.0 })
    /// #     }
    /// #     fn tokenize_count(&self, t: &str) -> CoreResult<u32> {
    /// #         Ok(t.split_whitespace().count() as u32) }
    /// #     fn is_ready(&self) -> bool { true }
    /// # }
    /// # fn main() {
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let mut agent = Agent::new(AgentConfig::default());
    /// let backend: Arc<dyn LlmBackend> = Arc::new(MockBackend);
    ///
    /// let (mut rx, run) = agent.prompt_stream("Hello", backend);
    /// let (result, reply) = tokio::join!(run, async move {
    ///     let mut reply = String::new();
    ///     while let Some(event) = rx.recv().await {
    ///         if let AgentEvent::MessageDelta { delta, .. } = event {
    ///             reply.push_str(&delta);
    ///         }
    ///     }
    ///     reply
    /// });
    /// result.unwrap();
    /// assert_eq!(reply, "Hi!");
    /// # });
    /// # }
    /// ```
    pub fn prompt_stream(
        &mut self,
        text: impl Into<String>,
        backend: impl Into<Backend>,
    ) -> (
        mpsc::UnboundedReceiver<AgentEvent>,
        impl std::future::Future<Output = CoreResult<()>> + '_,
    ) {
        let (tx, rx) = mpsc::unbounded_channel();
        let text = text.into();
        let backend = backend.into();
        let fut = async move { self.prompt(text, backend, tx).await };
        (rx, fut)
    }

    /// Run a turn and answer with the reply, for a caller that is not streaming.
    ///
    /// [`prompt`](Self::prompt) reports everything through events, which is what streaming
    /// wants and what a caller that only needs the answer has to unpick for itself. This
    /// runs the same turn, drains the events and hands back the assistant's final message.
    ///
    /// An error the agent reported as an event is returned as `Err` here: a caller with no
    /// event stream has nowhere else to see it, and answering `Ok` with no reply would be
    /// a failure that reads like a silence.
    pub async fn send(
        &mut self,
        text: impl Into<String>,
        backend: impl Into<Backend>,
    ) -> CoreResult<Message> {
        let (tx, mut rx) = mpsc::unbounded_channel();
        self.prompt(text, backend, tx).await?;

        // The channel is unbounded and the turn is over, so everything it produced is
        // already queued and draining it cannot block.
        let mut reply = None;
        let mut failed = None;
        while let Ok(event) = rx.try_recv() {
            match event {
                AgentEvent::TurnEnd { message, .. } => reply = Some(message),
                AgentEvent::Error { message } => failed = Some(message),
                _ => {}
            }
        }

        if let Some(message) = failed {
            return Err(CoreError::Agent(message));
        }
        reply.ok_or_else(|| CoreError::Agent("The agent produced no reply".into()))
    }

    /// Run a generation, and run it again while the [`RetryPolicy`] allows that.
    async fn generate(
        &self,
        backend: &Backend,
        tx: &mpsc::UnboundedSender<AgentEvent>,
    ) -> CoreResult<GenerationResult> {
        let mut failed = 0;
        loop {
            let streamed = Arc::new(AtomicBool::new(false));
            let error = match self.generate_once(backend, tx, streamed.clone()).await {
                Err(error @ CoreError::BackendUnreachable(_)) => error,
                done => return done,
            };
            failed += 1;
            let wait = self.retry.as_ref().and_then(|p| p.wait_after(failed));
            let Some(wait) = wait.filter(|_| {
                !streamed.load(Ordering::Relaxed) && !self.abort.load(Ordering::Relaxed)
            }) else {
                return Err(error);
            };

            log::warn!("Agent: {error}, trying again in {wait:?}");
            tx.send(AgentEvent::Warning {
                message: format!(
                    "{error}. Trying again in {:.1} s (retry {failed})",
                    wait.as_secs_f64()
                ),
            })
            .ok();
            self.wait_unless_aborted(wait).await?;
        }
    }

    async fn wait_unless_aborted(&self, wait: Duration) -> CoreResult<()> {
        let start = Instant::now();
        loop {
            if self.abort.load(Ordering::Relaxed) {
                return Err(CoreError::Aborted);
            }
            let left = wait.saturating_sub(start.elapsed());
            if left.is_zero() {
                return Ok(());
            }
            tokio::time::sleep(left.min(ABORT_POLL)).await;
        }
    }

    /// Run a single LLM generation over the current conversation.
    ///
    /// Prepares context (prune + template) and calls the backend on a blocking
    /// thread, streaming `MessageDelta` tokens and emitting `ContextBudget`.
    /// Returns the completed [`GenerationResult`], or a `CoreError` (context
    /// overflow, backend-not-ready, `Aborted`, or a generation failure).
    /// Sets `streamed` with the first token.
    async fn generate_once(
        &self,
        backend: &Backend,
        tx: &mpsc::UnboundedSender<AgentEvent>,
        streamed: Arc<AtomicBool>,
    ) -> CoreResult<GenerationResult> {
        let messages = self.messages.clone();
        let system_prompt = self.config.system_prompt.clone();
        let ctx_config = self.config.context_config.clone();
        let tool_schemas = self.tool_schemas();
        let params = self.config.inference_params.clone();
        let abort = self.abort.clone();
        let max_ctx = self.config.context_config.max_context_tokens;
        let template = self.template.clone();
        let token_tx = tx.clone();
        let budget_tx = tx.clone();

        let on_token: TokenCallback = Box::new(move |token, count, tps| {
            streamed.store(true, Ordering::Relaxed);
            token_tx
                .send(AgentEvent::MessageDelta {
                    delta: token.to_string(),
                    tokens_generated: count,
                    tokens_per_sec: tps,
                })
                .ok();
        });

        let report = move |prepared: &PreparedContext| {
            log::debug!(
                "Context prepared: tokens={}, kept={}, pruned={}",
                prepared.token_count,
                prepared.messages_included,
                prepared.messages_pruned,
            );
            budget_tx
                .send(AgentEvent::ContextBudget {
                    used_tokens: prepared.token_count,
                    max_tokens: max_ctx,
                    messages_in_context: prepared.messages_included,
                    messages_pruned: prepared.messages_pruned,
                })
                .ok();
        };

        match backend {
            // A local engine tokenizes and generates on the calling thread, so context
            // preparation goes to a blocking one along with it.
            Backend::Prompt(backend) => {
                let backend = backend.clone();
                log::debug!(
                    "Agent::generate_once: spawning blocking (max_tokens={}, temp={}, ctx={}, threads={})",
                    params.max_tokens,
                    params.temperature,
                    params.context_size,
                    params.n_threads,
                );

                let handle = tokio::task::spawn_blocking(move || {
                    if !backend.is_ready() {
                        return Err(CoreError::Backend("No model loaded".into()));
                    }

                    let prepared = prepare_context(
                        template.as_ref(),
                        &system_prompt,
                        &messages,
                        &tool_schemas,
                        &ctx_config,
                        &|text| backend.tokenize_count(text).unwrap_or(0),
                    )?;
                    report(&prepared);

                    backend.generate(&prepared.prompt, &params, abort, on_token)
                });

                handle.await.map_err(|e| {
                    log::error!("Agent::generate_once: blocking task panicked: {e}");
                    CoreError::Agent(format!("Inference task failed: {e}"))
                })?
            }

            // A hosted endpoint is I/O, and its token count is an estimate that costs
            // nothing, so preparation stays on this thread and only the request is awaited.
            #[cfg(feature = "chat-backend")]
            Backend::Chat(backend) => {
                if !backend.is_ready() {
                    return Err(CoreError::Backend("Backend not ready".into()));
                }

                let prepared = prepare_context(
                    template.as_ref(),
                    &system_prompt,
                    &messages,
                    &tool_schemas,
                    &ctx_config,
                    &|text| backend.tokenize_count(text),
                )?;
                report(&prepared);

                backend
                    .chat(
                        &prepared.system,
                        &prepared.messages,
                        &params,
                        abort,
                        on_token,
                    )
                    .await
            }
        }
    }

    /// Check a call's arguments against the schema of its [`Tool`].
    ///
    /// A call to an unknown tool passes: [`execute_tool`](Self::execute_tool) answers it.
    #[cfg(feature = "tools")]
    fn check_call(&self, call: &ToolCall) -> CoreResult<()> {
        let Some(tool) = self.tools.iter().find(|t| t.name() == call.name) else {
            return Ok(());
        };
        check_arguments(&tool.parameters_schema(), &call.arguments)
            .map_err(|e| CoreError::Tool(format!("invalid arguments for {}: {e}", call.name)))
    }

    /// Dispatch one parsed tool call to its registered [`Tool`].
    ///
    /// Returns `CoreError::Tool` when no tool matches the requested name.
    #[cfg(feature = "tools")]
    async fn execute_tool(
        &self,
        call: &ToolCall,
        tx: &mpsc::UnboundedSender<AgentEvent>,
    ) -> CoreResult<ToolOutput> {
        let Some(tool) = self.tools.iter().find(|t| t.name() == call.name) else {
            let available = self
                .tools
                .iter()
                .map(|t| t.name())
                .collect::<Vec<_>>()
                .join(", ");
            return Err(CoreError::Tool(format!(
                "unknown tool: {}. Available tools: {}",
                call.name, available
            )));
        };

        let ctx = ToolContext::new(&call.id, &call.name, self.abort.clone(), tx.clone());
        tool.execute(call.arguments.clone(), &ctx).await
    }

    /// Summarize-and-compress: when the conversation overflows under the
    /// `Summarize` strategy, replace the oldest droppable turns with a single
    /// pinned summary message so their gist survives instead of being dropped.
    ///
    /// Best-effort: any failure (backend not ready, summarizer error, abort)
    /// logs and returns, leaving the conversation untouched - the normal
    /// sliding-window pruning in `prepare_context` then applies.
    async fn compress_if_needed(
        &mut self,
        backend: &Backend,
        tx: &mpsc::UnboundedSender<AgentEvent>,
    ) {
        if self.config.context_config.prune_strategy != PruneStrategy::Summarize {
            return;
        }

        let messages = self.messages.clone();
        let system_prompt = self.config.system_prompt.clone();
        let tools = self.tool_schemas();
        let ctx_config = self.config.context_config.clone();
        let template = self.template.clone();
        let abort = self.abort.clone();
        let sum_params = InferenceParams {
            max_tokens: SUMMARY_MAX_TOKENS,
            ..self.config.inference_params.clone()
        };

        let outcome: Option<(Vec<usize>, String, GenerationResult)> = match backend {
            // Plan and summarize on a blocking thread: tokenizing and generating both block.
            Backend::Prompt(backend) => {
                let backend = backend.clone();
                tokio::task::spawn_blocking(move || {
                    if !backend.is_ready() {
                        return None;
                    }
                    let counter = |text: &str| backend.tokenize_count(text).unwrap_or(0);
                    let (remove, _asked, prompt) = plan_summary(
                        template.as_ref(),
                        &system_prompt,
                        &messages,
                        &tools,
                        &ctx_config,
                        &counter,
                    )?;

                    let gen = backend
                        .generate(&prompt, &sum_params, abort, Box::new(|_, _, _| {}))
                        .ok()?;
                    let summary = gen.text.trim().to_string();
                    (!summary.is_empty()).then_some((remove, summary, gen))
                })
                .await
                .ok()
                .flatten()
            }

            #[cfg(feature = "chat-backend")]
            Backend::Chat(backend) => {
                let counter = |text: &str| backend.tokenize_count(text);
                let planned = backend.is_ready().then(|| {
                    plan_summary(
                        template.as_ref(),
                        &system_prompt,
                        &messages,
                        &tools,
                        &ctx_config,
                        &counter,
                    )
                });

                match planned.flatten() {
                    None => None,
                    Some((remove, asked, _prompt)) => backend
                        .chat(
                            SUMMARY_SYSTEM,
                            std::slice::from_ref(&asked),
                            &sum_params,
                            abort,
                            Box::new(|_, _, _| {}),
                        )
                        .await
                        .ok()
                        .and_then(|gen| {
                            let summary = gen.text.trim().to_string();
                            (!summary.is_empty()).then_some((remove, summary, gen))
                        }),
                }
            }
        };

        let Some((remove, summary, gen)) = outcome else {
            return;
        };

        self.fold_into_summary(&remove, summary);
        tx.send(AgentEvent::Warning {
            message: format!(
                "Summarized {} earlier message(s) to fit the context window",
                remove.len()
            ),
        })
        .ok();
        tx.send(AgentEvent::SummarizationStats {
            messages_summarized: remove.len(),
            tokens_generated: gen.tokens_generated,
            prompt_tokens: gen.prompt_tokens,
            tokens_per_sec: gen.tokens_per_sec,
            time_to_first_token_ms: gen.time_to_first_token_ms,
            generation_time_ms: gen.generation_time_ms,
        })
        .ok();
    }

    /// Remove the given message indices and splice a single pinned summary
    /// message in at the earliest removed position.
    fn fold_into_summary(&mut self, remove: &[usize], summary: String) {
        if remove.is_empty() {
            return;
        }
        let insert_at = *remove.iter().min().unwrap();
        let mut sorted = remove.to_vec();
        sorted.sort_unstable();
        for &i in sorted.iter().rev() {
            if i < self.messages.len() {
                self.messages.remove(i);
            }
        }
        let summary_msg =
            Message::user(self.next_id(), format!("{SUMMARY_MARKER}\n{summary}")).pinned();
        let at = insert_at.min(self.messages.len());
        self.messages.insert(at, summary_msg);
        log::info!(
            "Folded {} messages into a pinned summary at index {at}",
            remove.len()
        );
    }
}

/// How one round of tool calls ended.
#[cfg(feature = "tools")]
struct ToolRound {
    /// An abort was requested while the tools ran.
    aborted: bool,
    /// At least one call answered with a pending output.
    pending: bool,
}

/// What came of a tool call before it ran.
#[cfg(feature = "tools")]
enum Review {
    Run,
    /// The arguments do not fit the tool's schema.
    Invalid(CoreError),
    /// The approval hook refused, with its reason.
    Denied(String),
}

/// Drive `runs` together, at most `limit` at a time and started in order. Answers their
/// outputs in the same order.
#[cfg(feature = "tools")]
async fn join_in_order<F: Future>(runs: Vec<F>, limit: usize) -> Vec<F::Output> {
    let mut runs: Vec<_> = runs.into_iter().map(|run| (Box::pin(run), None)).collect();
    poll_fn(|cx| {
        let mut running = 0;
        for (run, output) in runs.iter_mut().filter(|(_, output)| output.is_none()) {
            if running == limit {
                break;
            }
            match run.as_mut().poll(cx) {
                Poll::Ready(value) => *output = Some(value),
                Poll::Pending => running += 1,
            }
        }
        if running == 0 {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    })
    .await;
    runs.into_iter().filter_map(|(_, output)| output).collect()
}

/// What a summarization pass would fold away and what it would ask for, worked out without
/// touching a backend. `None` when everything fits and there is nothing to fold.
///
/// Answers with the message indices to remove, the request as a [`Message`] for a chat
/// backend, and the same request formatted for a prompt backend.
fn plan_summary(
    template: &dyn ChatTemplate,
    system_prompt: &str,
    messages: &[Message],
    tools: &[ToolSchema],
    ctx_config: &ContextConfig,
    counter: &dyn Fn(&str) -> u32,
) -> Option<(Vec<usize>, Message, String)> {
    let plan = plan_prune(
        template,
        system_prompt,
        messages,
        tools,
        ctx_config,
        counter,
    )
    .ok()?;
    if plan.dropped.is_empty() {
        return None; // everything fits - nothing to summarize
    }

    // Indices to fold away: the dropped turns plus any prior summary (pinned, so it never
    // lands in `dropped`) - consolidated into one.
    let mut remove: Vec<usize> = plan.dropped.iter().flat_map(|r| r.clone()).collect();
    let prior_summary = messages
        .iter()
        .position(|m| m.pinned && m.content.starts_with(SUMMARY_MARKER));
    let prior_body = prior_summary.map(|i| {
        remove.push(i);
        messages[i]
            .content
            .strip_prefix(SUMMARY_MARKER)
            .unwrap_or(&messages[i].content)
            .trim()
            .to_string()
    });
    remove.sort_unstable();
    remove.dedup();

    let transcript = render_transcript(messages, &remove);
    let mut body = String::new();
    if let Some(prev) = prior_body.filter(|s| !s.is_empty()) {
        body.push_str("Earlier summary:\n");
        body.push_str(&prev);
        body.push_str("\n\n");
    }
    body.push_str("Conversation excerpt:\n");
    body.push_str(&transcript);

    let instruction = "You compress conversation history. Summarize the \
         material below into a concise note that preserves key facts, \
         decisions, names, and unresolved questions. Reply with only the \
         summary.";
    let asked = Message::user("summary-req", format!("{instruction}\n\n{body}"));
    let prompt = template.format(SUMMARY_SYSTEM, std::slice::from_ref(&asked), &[]);

    Some((remove, asked, prompt))
}

/// Render selected messages as a plain-text transcript for summarization.
fn render_transcript(messages: &[Message], indices: &[usize]) -> String {
    indices
        .iter()
        .filter_map(|&i| messages.get(i))
        .map(|m| {
            let role = match m.role {
                Role::User => "User",
                Role::Assistant | Role::ToolCall => "Assistant",
                Role::ToolResult => "Tool",
                Role::System => "System",
            };
            format!("{role}: {}", m.content)
        })
        .collect::<Vec<_>>()
        .join("\n")
}
