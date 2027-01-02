//! The message-native half of the OpenAI-compatible backend.
//!
//! `http_backend_tests` covers the prompt path, which is synchronous and cannot run inside
//! a Tokio runtime. This one is async, and its subject is the thing the prompt path cannot
//! do: send a conversation as a conversation.
#![cfg(all(feature = "http-backend", feature = "chat-backend"))]

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use orion_core::backends::{OpenAiConfig, OpenAiHttpBackend};
use orion_core::{ChatBackend, CoreError, InferenceParams, Message, Role};

/// A one-shot server that answers with a streamed reply and hands back the request body it
/// was sent, which is the half worth asserting on.
fn stand_in(sse: String) -> (String, thread::JoinHandle<String>) {
    serve(move |stream| {
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\
             Connection: close\r\n\r\n{sse}",
            sse.len()
        );
        let _ = stream.write_all(response.as_bytes());
    })
}

fn serve(
    reply: impl FnOnce(&mut TcpStream) + Send + 'static,
) -> (String, thread::JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");

    let handle = thread::spawn(move || -> String {
        let mut sent = String::new();
        if let Ok((mut stream, _)) = listener.accept() {
            let mut buf = [0u8; 8192];
            let read = stream.read(&mut buf).unwrap_or(0);
            sent = String::from_utf8_lossy(&buf[..read]).into_owned();

            reply(&mut stream);
            let _ = stream.flush();
        }
        sent
    });

    (format!("http://{addr}/v1"), handle)
}

/// Two content deltas, a usage block and the sentinel, which is what a real one sends.
fn streamed(head: &str, tail: &str) -> String {
    format!(
        "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{head}\"}}}}]}}\n\n\
         data: {{\"choices\":[{{\"delta\":{{\"content\":\"{tail}\"}}}}]}}\n\n\
         data: {{\"choices\":[{{\"delta\":{{}}}}],\"usage\":{{\"prompt_tokens\":11,\"completion_tokens\":2}}}}\n\n\
         data: [DONE]\n\n"
    )
}

fn backend(base_url: String) -> OpenAiHttpBackend {
    OpenAiHttpBackend::new(OpenAiConfig::new(base_url, "test-model")).expect("build backend")
}

/// The body of an HTTP request, which is whatever follows the blank line.
fn body(sent: &str) -> serde_json::Value {
    let at = sent.find("\r\n\r\n").expect("headers end");
    serde_json::from_str(&sent[at + 4..]).expect("a JSON body")
}

#[tokio::test]
async fn chat_preserves_a_character_split_across_chunks() {
    let (url, server) = serve(|stream| {
        // HTTP chunk boundaries survive even if TCP coalesces the writes.
        stream
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                  Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
            )
            .unwrap();
        let sse = streamed("café ", "日本");
        let (first, second) = sse.as_bytes().split_at(sse.find('é').unwrap() + 1);
        for chunk in [first, second] {
            write!(stream, "{:x}\r\n", chunk.len()).unwrap();
            stream.write_all(chunk).unwrap();
            stream.write_all(b"\r\n").unwrap();
        }
        stream.write_all(b"0\r\n\r\n").unwrap();
    });

    let answer = backend(url)
        .chat(
            "",
            &[Message::user("1", "Hello")],
            &InferenceParams::default(),
            Arc::new(AtomicBool::new(false)),
            Box::new(|_, _, _| {}),
        )
        .await
        .expect("the turn");
    server.join().unwrap();
    assert_eq!(answer.text, "café 日本");
}

#[tokio::test]
async fn a_conversation_is_sent_as_turns_and_not_as_one_user_message() {
    let (url, server) = stand_in(streamed("Atl", "antis."));

    let answer = backend(url)
        .chat(
            "You are Odin.",
            &[
                Message::user("1", "Where is it?"),
                Message::assistant("2", "Under the sea."),
                Message::user("3", "And who lives there?"),
            ],
            &InferenceParams::default(),
            Arc::new(AtomicBool::new(false)),
            Box::new(|_, _, _| {}),
        )
        .await
        .expect("the turn");

    assert_eq!(answer.text, "Atlantis.");
    // The server's own counts win over what was streamed.
    assert_eq!(answer.tokens_generated, 2);
    assert_eq!(answer.prompt_tokens, 11);

    let sent = body(&server.join().unwrap());
    let turns: Vec<(&str, &str)> = sent["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .map(|turn| {
            (
                turn["role"].as_str().unwrap(),
                turn["content"].as_str().unwrap(),
            )
        })
        .collect();

    assert_eq!(
        turns,
        vec![
            ("system", "You are Odin."),
            ("user", "Where is it?"),
            ("assistant", "Under the sea."),
            ("user", "And who lives there?"),
        ],
        "the conversation must arrive as roles, not collapsed into one turn",
    );

    // The failure this path exists to prevent: no chat template reaches the server.
    assert!(!sent["messages"].to_string().contains("<|im_start|>"));
    // Sent to the chat endpoint, whatever the config's endpoint says, since a message list
    // has only one endpoint it can mean.
    assert!(sent.get("prompt").is_none());
}

#[tokio::test]
async fn accepts_sse_data_lines_without_a_space_after_the_colon() {
    let sse = "data:{\"choices\":[{\"delta\":{\"content\":\"Atl\"}}]}\n\n\
               data:{\"choices\":[{\"delta\":{\"content\":\"antis.\"}}]}\n\n\
               data:{\"choices\":[{\"delta\":{}}],\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":2}}\n\n\
               data:[DONE]\n\n"
        .to_string();
    let (url, server) = stand_in(sse);

    let answer = backend(url)
        .chat(
            "",
            &[Message::user("1", "Where?")],
            &InferenceParams::default(),
            Arc::new(AtomicBool::new(false)),
            Box::new(|_, _, _| {}),
        )
        .await
        .expect("the turn");

    assert_eq!(answer.text, "Atlantis.");
    assert_eq!(answer.tokens_generated, 2);
    assert_eq!(answer.prompt_tokens, 11);
    let _ = server.join().unwrap();
}

#[tokio::test]
async fn the_pieces_are_handed_over_as_they_arrive() {
    let (url, server) = stand_in(streamed("Atl", "antis."));
    let seen = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));

    let collected = seen.clone();
    backend(url)
        .chat(
            "",
            &[Message::user("1", "Where?")],
            &InferenceParams::default(),
            Arc::new(AtomicBool::new(false)),
            Box::new(move |piece, _, _| collected.lock().unwrap().push(piece.to_string())),
        )
        .await
        .expect("the turn");

    assert_eq!(*seen.lock().unwrap(), vec!["Atl", "antis."]);

    // An empty system prompt is not sent as an empty turn.
    let sent = body(&server.join().unwrap());
    assert_eq!(sent["messages"].as_array().unwrap().len(), 1);
    assert_eq!(sent["messages"][0]["role"], "user");
}

#[tokio::test]
async fn a_tool_result_is_carried_as_an_observation_rather_than_a_tool_role() {
    let (url, server) = stand_in(streamed("Th", "anks."));

    let mut result = Message::user("2", "42");
    result.role = Role::ToolResult;

    backend(url)
        .chat(
            "",
            &[Message::user("1", "Add them"), result],
            &InferenceParams::default(),
            Arc::new(AtomicBool::new(false)),
            Box::new(|_, _, _| {}),
        )
        .await
        .expect("the turn");

    let sent = body(&server.join().unwrap());
    let last = &sent["messages"][1];

    // The API's `tool` role wants a `tool_call_id` that this crate's text convention never
    // mints, so the observation goes over as something the model can simply read.
    assert_eq!(last["role"], "user");
    assert!(last["content"].as_str().unwrap().contains("[Tool result]"));
    assert!(last["content"].as_str().unwrap().contains("42"));
}

const EVENT_STREAM: &[u8] =
    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";

fn delta(text: &str) -> String {
    format!("data: {{\"choices\":[{{\"delta\":{{\"content\":\"{text}\"}}}}]}}\n\n")
}

/// Keep the connection open and silent until the client hangs up.
///
/// The client hangs up on a runtime thread, so a test that joins the server needs a second one.
fn stay_silent(stream: &mut TcpStream) {
    while stream.read(&mut [0u8; 1024]).is_ok_and(|read| read > 0) {}
}

#[tokio::test]
async fn a_reply_that_keeps_arriving_outlasts_the_timeout() {
    let timeout = Duration::from_millis(600);
    let (url, server) = serve(|stream| {
        stream.write_all(EVENT_STREAM).unwrap();
        for _ in 0..12 {
            thread::sleep(Duration::from_millis(100));
            stream.write_all(delta("a").as_bytes()).unwrap();
        }
        stream.write_all(b"data: [DONE]\n\n").unwrap();
    });
    let config = OpenAiConfig::new(url, "test-model").with_timeout(timeout);

    let started = Instant::now();
    let answer = OpenAiHttpBackend::new(config)
        .expect("build backend")
        .chat(
            "",
            &[Message::user("1", "Hello")],
            &InferenceParams::default(),
            Arc::new(AtomicBool::new(false)),
            Box::new(|_, _, _| {}),
        )
        .await;

    assert_eq!(answer.expect("the whole reply").text, "a".repeat(12));
    assert!(started.elapsed() > timeout, "the reply was not a long one");
    server.join().unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_server_that_goes_silent_still_times_out() {
    for head in [Vec::new(), [EVENT_STREAM, delta("a").as_bytes()].concat()] {
        let (url, server) = serve(move |stream| {
            stream.write_all(&head).unwrap();
            stay_silent(stream);
        });
        let config = OpenAiConfig::new(url, "test-model").with_timeout(Duration::from_millis(300));

        let answer = OpenAiHttpBackend::new(config)
            .expect("build backend")
            .chat(
                "",
                &[Message::user("1", "Hello")],
                &InferenceParams::default(),
                Arc::new(AtomicBool::new(false)),
                Box::new(|_, _, _| {}),
            )
            .await;

        assert!(
            matches!(answer, Err(CoreError::BackendUnreachable(_))),
            "got {answer:?}"
        );
        server.join().unwrap();
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_abort_does_not_wait_for_a_silent_server() {
    let error_head = b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 9\r\n\r\n";
    for (silent, head) in [
        ("before the response", Vec::new()),
        (
            "after a chunk",
            [EVENT_STREAM, delta("a").as_bytes()].concat(),
        ),
        ("inside an error", error_head.to_vec()),
    ] {
        let (url, server) = serve(move |stream| {
            stream.write_all(&head).unwrap();
            stay_silent(stream);
        });
        let config = OpenAiConfig::new(url, "test-model").with_timeout(Duration::from_secs(5));
        let abort = Arc::new(AtomicBool::new(false));
        let flag = abort.clone();
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(200));
            flag.store(true, Ordering::Relaxed);
        });

        let started = Instant::now();
        let answer = OpenAiHttpBackend::new(config)
            .expect("build backend")
            .chat(
                "",
                &[Message::user("1", "Hello")],
                &InferenceParams::default(),
                abort,
                Box::new(|_, _, _| {}),
            )
            .await;

        assert!(
            matches!(answer, Err(CoreError::Aborted)),
            "silent {silent}: got {answer:?}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "silent {silent}: the abort took {:?}",
            started.elapsed()
        );
        server.join().unwrap();
    }
}
