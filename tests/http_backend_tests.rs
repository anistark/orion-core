//! Tests for the OpenAI-compatible HTTP backend against a mocked SSE server.
//!
//! `reqwest::blocking` cannot run inside a Tokio runtime, so these are plain
//! `#[test]`s calling the synchronous `generate` directly.
#![cfg(feature = "http-backend")]

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use orion_core::backends::{OpenAiConfig, OpenAiEndpoint, OpenAiHttpBackend};
use orion_core::{estimate_tokens, CoreError, InferenceParams, LlmBackend};

/// Spin up a one-shot HTTP server that replies with `status_line` and `body`,
/// then closes. Returns the base URL (`http://127.0.0.1:PORT/v1`) and a handle
/// that yields the raw request the client sent (request line, headers, body).
fn spawn_server(
    status_line: &'static str,
    content_type: &'static str,
    body: String,
) -> (String, thread::JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");

    let handle = thread::spawn(move || -> String {
        let mut captured = String::new();
        if let Ok((mut stream, _)) = listener.accept() {
            // Read the request so the client's write completes. Localhost sends
            // this small request in a single segment.
            let mut buf = [0u8; 4096];
            let n = stream.read(&mut buf).unwrap_or(0);
            captured = String::from_utf8_lossy(&buf[..n]).into_owned();

            let response = format!(
                "{status_line}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n\
                 Connection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.flush();
        }
        captured
    });

    (format!("http://{addr}/v1"), handle)
}

fn backend(base_url: String) -> OpenAiHttpBackend {
    OpenAiHttpBackend::new(OpenAiConfig::new(base_url, "test-model")).expect("build backend")
}

fn backend_with(base_url: String, endpoint: OpenAiEndpoint) -> OpenAiHttpBackend {
    OpenAiHttpBackend::new(OpenAiConfig::new(base_url, "test-model").with_endpoint(endpoint))
        .expect("build backend")
}

#[test]
fn prompt_backend_uses_the_shared_token_estimate_and_is_ready() {
    // No server or credentials are needed for these local trait methods.
    let backend = backend("http://127.0.0.1:1/v1".to_string());
    for (text, expected) in [
        ("", 1),
        ("a", 1),
        ("1234567", 1),
        ("12345678", 2),
        ("123456789012", 3),
        ("é日本🙂abcd", 2),
    ] {
        assert_eq!(estimate_tokens(text), expected);
        assert_eq!(
            LlmBackend::tokenize_count(&backend, text).unwrap(),
            expected
        );
    }
    assert!(LlmBackend::is_ready(&backend));
}

fn no_abort() -> Arc<AtomicBool> {
    Arc::new(AtomicBool::new(false))
}

const SSE_STREAM: &str = "\
data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\
\n\
data: {\"choices\":[{\"delta\":{\"content\":\", \"}}]}\n\
\n\
data: {\"choices\":[{\"delta\":{\"content\":\"world!\"}}]}\n\
\n\
data: {\"choices\":[],\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":3,\"total_tokens\":14}}\n\
\n\
data: [DONE]\n\
\n";

#[test]
fn streams_tokens_and_maps_usage() {
    let (url, srv) = spawn_server(
        "HTTP/1.1 200 OK",
        "text/event-stream",
        SSE_STREAM.to_string(),
    );
    let backend = backend(url);

    let collected = Arc::new(std::sync::Mutex::new(String::new()));
    let sink = collected.clone();
    let on_token = Box::new(move |tok: &str, _n: u32, _tps: f64| {
        sink.lock().unwrap().push_str(tok);
    });

    let result = backend
        .generate("hi", &InferenceParams::default(), no_abort(), on_token)
        .expect("generate");

    // Tokens were streamed through the callback in order.
    assert_eq!(*collected.lock().unwrap(), "Hello, world!");
    // The full text is assembled.
    assert_eq!(result.text, "Hello, world!");
    // Counts come from the server's usage block, not the streamed-chunk count.
    assert_eq!(result.prompt_tokens, 11);
    assert_eq!(result.tokens_generated, 3);

    // The default endpoint posts to chat/completions with a messages array.
    let request = srv.join().expect("server thread");
    assert!(request.contains("POST /v1/chat/completions"), "{request}");
    assert!(request.contains("\"messages\""), "{request}");
    assert!(!request.contains("\"prompt\""), "{request}");
}

#[test]
fn accepts_sse_data_lines_without_a_space_after_the_colon() {
    let stream = "\
data:{\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\
\n\
data:{\"choices\":[{\"delta\":{\"content\":\"!\"}}]}\n\
\n\
data:[DONE]\n\
\n";
    let (url, _srv) = spawn_server("HTTP/1.1 200 OK", "text/event-stream", stream.to_string());
    let backend = backend(url);

    let result = backend
        .generate(
            "hi",
            &InferenceParams::default(),
            no_abort(),
            Box::new(|_, _, _| {}),
        )
        .expect("generate");

    assert_eq!(result.text, "Hello!");
    assert_eq!(result.tokens_generated, 2);
}

#[test]
fn completions_endpoint_sends_raw_prompt() {
    // Completion-style stream: content arrives under `choices[0].text`.
    let stream = "\
data: {\"choices\":[{\"text\":\"raw \"}]}\n\
\n\
data: {\"choices\":[{\"text\":\"answer\"}]}\n\
\n\
data: {\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2,\"total_tokens\":7}}\n\
\n\
data: [DONE]\n\
\n";
    let (url, srv) = spawn_server("HTTP/1.1 200 OK", "text/event-stream", stream.to_string());
    let backend = backend_with(url, OpenAiEndpoint::Completions);

    let result = backend
        .generate(
            "<|im_start|>user\nhi<|im_end|>",
            &InferenceParams::default(),
            no_abort(),
            Box::new(|_, _, _| {}),
        )
        .expect("generate");

    assert_eq!(result.text, "raw answer");
    assert_eq!(result.tokens_generated, 2);
    assert_eq!(result.prompt_tokens, 5);

    // Posts to completions with the already-templated prompt sent verbatim.
    let request = srv.join().expect("server thread");
    assert!(request.contains("POST /v1/completions"), "{request}");
    assert!(request.contains("\"prompt\""), "{request}");
    assert!(!request.contains("\"messages\""), "{request}");
    // The chat-template markup reached the body intact (not re-wrapped).
    assert!(request.contains("im_start"), "{request}");
}

#[test]
fn falls_back_to_streamed_count_without_usage() {
    // Same stream but no usage chunk: completion count falls back to the number
    // of streamed content chunks.
    let no_usage = "\
data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\
\n\
data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\
\n\
data: [DONE]\n\
\n";
    let (url, _srv) = spawn_server("HTTP/1.1 200 OK", "text/event-stream", no_usage.to_string());
    let backend = backend(url);

    let result = backend
        .generate(
            "hi",
            &InferenceParams::default(),
            no_abort(),
            Box::new(|_, _, _| {}),
        )
        .expect("generate");

    assert_eq!(result.text, "ab");
    assert_eq!(result.tokens_generated, 2);
    assert_eq!(result.prompt_tokens, 0);
}

#[test]
fn aborts_mid_stream() {
    let (url, _srv) = spawn_server(
        "HTTP/1.1 200 OK",
        "text/event-stream",
        SSE_STREAM.to_string(),
    );
    let backend = backend(url);

    // Abort already requested: the loop must bail with `Aborted` rather than
    // finishing the stream.
    let abort = Arc::new(AtomicBool::new(true));
    let err = backend
        .generate(
            "hi",
            &InferenceParams::default(),
            abort,
            Box::new(|_, _, _| {}),
        )
        .expect_err("should abort");

    assert!(matches!(err, CoreError::Aborted), "got {err:?}");
}

#[test]
fn endpoint_error_maps_to_backend() {
    let (url, _srv) = spawn_server(
        "HTTP/1.1 500 Internal Server Error",
        "application/json",
        "{\"error\":\"boom\"}".to_string(),
    );
    let backend = backend(url);

    let err = backend
        .generate(
            "hi",
            &InferenceParams::default(),
            no_abort(),
            Box::new(|_, _, _| {}),
        )
        .expect_err("should error");

    match err {
        CoreError::Backend(msg) => {
            assert!(
                msg.contains("500"),
                "message should carry the status: {msg}"
            );
        }
        other => panic!("expected Backend, got {other:?}"),
    }
}

#[test]
fn unreachable_endpoint_maps_to_backend_unreachable() {
    // Bind a port, then drop the listener so nothing is listening there.
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    drop(listener);
    let url = format!("http://{addr}/v1");
    let backend = backend(url);

    let err = backend
        .generate(
            "hi",
            &InferenceParams::default(),
            no_abort(),
            Box::new(|_, _, _| {}),
        )
        .expect_err("should fail to connect");

    assert!(
        matches!(err, CoreError::BackendUnreachable(_)),
        "got {err:?}"
    );
}

const EVENT_STREAM: &[u8] =
    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";

const DELTA: &[u8] = b"data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n";

/// Like `spawn_server`, but `reply` decides what is written and when.
fn serve(reply: impl FnOnce(&mut TcpStream) + Send + 'static) -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        let _ = stream.read(&mut [0u8; 4096]);
        reply(&mut stream);
    });
    (format!("http://{addr}/v1"), handle)
}

/// Keep the connection open and silent until the client hangs up.
fn stay_silent(stream: &mut TcpStream) {
    while stream.read(&mut [0u8; 1024]).is_ok_and(|read| read > 0) {}
}

#[test]
fn a_reply_that_keeps_arriving_outlasts_the_timeout() {
    let timeout = Duration::from_millis(600);
    let (url, server) = serve(|stream| {
        stream.write_all(EVENT_STREAM).unwrap();
        for _ in 0..12 {
            thread::sleep(Duration::from_millis(100));
            stream.write_all(DELTA).unwrap();
        }
        // No `[DONE]`: closing the stream ends the reply too.
    });
    let config = OpenAiConfig::new(url, "test-model").with_timeout(timeout);

    let started = Instant::now();
    let result = OpenAiHttpBackend::new(config)
        .expect("build backend")
        .generate(
            "hi",
            &InferenceParams::default(),
            no_abort(),
            Box::new(|_, _, _| {}),
        )
        .expect("the whole reply");

    assert_eq!(result.text, "a".repeat(12));
    assert_eq!(result.tokens_generated, 12);
    assert!(started.elapsed() > timeout, "the reply was not a long one");
    server.join().unwrap();
}

#[test]
fn a_server_that_goes_silent_still_times_out() {
    for head in [Vec::new(), [EVENT_STREAM, DELTA].concat()] {
        let (url, server) = serve(move |stream| {
            stream.write_all(&head).unwrap();
            stay_silent(stream);
        });
        let config = OpenAiConfig::new(url, "test-model").with_timeout(Duration::from_millis(300));

        let result = OpenAiHttpBackend::new(config)
            .expect("build backend")
            .generate(
                "hi",
                &InferenceParams::default(),
                no_abort(),
                Box::new(|_, _, _| {}),
            );

        assert!(
            matches!(result, Err(CoreError::BackendUnreachable(_))),
            "got {result:?}"
        );
        server.join().unwrap();
    }
}

#[test]
fn an_abort_does_not_wait_for_a_silent_server() {
    for (silent, head) in [
        ("before the response", Vec::new()),
        ("after a chunk", [EVENT_STREAM, DELTA].concat()),
    ] {
        // Not joined: the reader keeps the connection until its own wait times out.
        let (url, _server) = serve(move |stream| {
            stream.write_all(&head).unwrap();
            stay_silent(stream);
        });
        let config = OpenAiConfig::new(url, "test-model").with_timeout(Duration::from_secs(5));
        let abort = no_abort();
        let flag = abort.clone();
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(200));
            flag.store(true, Ordering::Relaxed);
        });

        let started = Instant::now();
        let result = OpenAiHttpBackend::new(config)
            .expect("build backend")
            .generate(
                "hi",
                &InferenceParams::default(),
                abort,
                Box::new(|_, _, _| {}),
            );

        assert!(
            matches!(result, Err(CoreError::Aborted)),
            "silent {silent}: got {result:?}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "silent {silent}: the abort took {:?}",
            started.elapsed()
        );
    }
}

#[test]
fn an_abort_hangs_up_on_a_server_that_only_sends_comments() {
    let (url, server) = serve(|stream| {
        stream.write_all(EVENT_STREAM).unwrap();
        let started = Instant::now();
        while stream.write_all(b": ping\n\n").is_ok() {
            assert!(
                started.elapsed() < Duration::from_secs(5),
                "the client still listens"
            );
            thread::sleep(Duration::from_millis(50));
        }
    });
    let config = OpenAiConfig::new(url, "test-model");
    let abort = no_abort();
    let flag = abort.clone();
    thread::spawn(move || {
        thread::sleep(Duration::from_millis(200));
        flag.store(true, Ordering::Relaxed);
    });

    let result = OpenAiHttpBackend::new(config)
        .expect("build backend")
        .generate(
            "hi",
            &InferenceParams::default(),
            abort,
            Box::new(|_, _, _| {}),
        );

    assert!(matches!(result, Err(CoreError::Aborted)), "got {result:?}");
    server.join().expect("the connection was closed");
}

#[test]
fn openai_backend_reports_model_name_and_default_is_none() {
    use orion_core::{Backend, GenerationResult, TokenCallback};

    let config = OpenAiConfig::new("http://127.0.0.1:0/v1", "my-model-1");
    let backend = Arc::new(OpenAiHttpBackend::new(config).expect("build backend"));

    assert_eq!(LlmBackend::model_name(backend.as_ref()), Some("my-model-1"));
    let as_prompt: Backend = (backend.clone() as Arc<dyn LlmBackend>).into();
    assert_eq!(as_prompt.model_name(), Some("my-model-1"));

    #[cfg(feature = "chat-backend")]
    {
        use orion_core::ChatBackend;
        assert_eq!(
            ChatBackend::model_name(backend.as_ref()),
            Some("my-model-1")
        );
        let as_chat: Backend = (backend as Arc<dyn ChatBackend>).into();
        assert_eq!(as_chat.model_name(), Some("my-model-1"));
    }

    struct Unnamed;
    impl LlmBackend for Unnamed {
        fn generate(
            &self,
            _prompt: &str,
            _params: &InferenceParams,
            _abort: Arc<AtomicBool>,
            _on_token: TokenCallback,
        ) -> orion_core::CoreResult<GenerationResult> {
            unimplemented!()
        }
        fn is_ready(&self) -> bool {
            true
        }
    }
    let unnamed: Backend = (Arc::new(Unnamed) as Arc<dyn LlmBackend>).into();
    assert_eq!(unnamed.model_name(), None);
}

#[test]
fn optional_inference_params_omitted_when_unset_and_sent_when_set() {
    let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n";

    // Default params omit seed, top_p, and stop.
    let (url, handle) = spawn_server("HTTP/1.1 200 OK", "text/event-stream", sse.into());
    backend(url)
        .generate(
            "hi",
            &InferenceParams::default(),
            no_abort(),
            Box::new(|_, _, _| {}),
        )
        .expect("generate with default params");
    let raw = handle.join().expect("server thread");
    let body: serde_json::Value =
        serde_json::from_str(raw.split("\r\n\r\n").nth(1).expect("body")).expect("json");
    assert!(body.get("seed").is_none());
    assert!(body.get("top_p").is_none());
    assert!(body.get("stop").is_none());

    // Configured optional params are forwarded verbatim on the prompt path.
    let params = InferenceParams {
        seed: Some(42),
        top_p: Some(0.9),
        stop: vec!["END".into(), "###".into()],
        ..Default::default()
    };
    let (url, handle) = spawn_server("HTTP/1.1 200 OK", "text/event-stream", sse.into());
    backend(url)
        .generate("hi", &params, no_abort(), Box::new(|_, _, _| {}))
        .expect("generate with optional params");
    let raw = handle.join().expect("server thread");
    let body: serde_json::Value =
        serde_json::from_str(raw.split("\r\n\r\n").nth(1).expect("body")).expect("json");
    assert_eq!(body["seed"], 42);
    assert!((body["top_p"].as_f64().expect("top_p") - 0.9).abs() < 1e-5);
    assert_eq!(body["stop"], serde_json::json!(["END", "###"]));

    #[cfg(feature = "chat-backend")]
    {
        use orion_core::{ChatBackend, Message};

        let (url, handle) = spawn_server("HTTP/1.1 200 OK", "text/event-stream", sse.into());
        let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
        let messages = [Message::user("m1", "hi")];
        rt.block_on(backend(url).chat(
            "sys",
            &messages,
            &params,
            no_abort(),
            Box::new(|_, _, _| {}),
        ))
        .expect("chat with optional params");
        let raw = handle.join().expect("server thread");
        let body: serde_json::Value =
            serde_json::from_str(raw.split("\r\n\r\n").nth(1).expect("body")).expect("json");
        assert_eq!(body["seed"], 42);
        assert!((body["top_p"].as_f64().expect("top_p") - 0.9).abs() < 1e-5);
        assert_eq!(body["stop"], serde_json::json!(["END", "###"]));
    }
}
