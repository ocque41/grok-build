use super::*;

use serial_test::serial;

#[tokio::test(flavor = "current_thread")]
#[serial]
async fn connect_through_handle_prompt_surfaces_output_without_sampling() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let home = tempfile::TempDir::new().expect("temporary GROK_HOME");
            // SAFETY: this test is serialized because GROK_HOME is process-global.
            unsafe { std::env::set_var("GROK_HOME", home.path()) };

            let (gateway_tx, _gateway_rx) =
                tokio::sync::mpsc::unbounded_channel::<xai_acp_lib::AcpClientMessage>();
            let (persistence_tx, mut persistence_rx) =
                tokio::sync::mpsc::unbounded_channel::<PersistenceMsg>();
            let (actor, mut event_rx) =
                support::create_test_actor_ex(0, 256_000, 85, gateway_tx, persistence_tx).await;
            let actor = std::sync::Arc::new(actor);
            let surfaced =
                std::sync::Arc::new(parking_lot::Mutex::new(Vec::<(String, bool)>::new()));
            let surfaced_task = std::sync::Arc::clone(&surfaced);
            tokio::task::spawn_local(async move {
                while let Some(event) = event_rx.recv().await {
                    match event {
                        crate::session::replay_events::SessionEvent::Notification(
                            crate::session::replay_events::SessionNotification::Acp(notification),
                        ) => {
                            if let acp::SessionUpdate::AgentMessageChunk(chunk) =
                                &notification.update
                                && let acp::ContentBlock::Text(text) = &chunk.content
                            {
                                let host_turn =
                                    crate::session::storage::is_host_turn_chunk(&chunk);
                                surfaced_task.lock().push((text.text.clone(), host_turn));
                            }
                        }
                        crate::session::replay_events::SessionEvent::FlushReplay { respond_to } => {
                            if let Some(tx) = respond_to {
                                let _ = tx.send(());
                            }
                        }
                        crate::session::replay_events::SessionEvent::Notification(_) => {}
                    }
                }
            });

            let result = tokio::time::timeout(
                std::time::Duration::from_secs(5),
                actor.handle_prompt(
                    "connect-command-test",
                    vec![acp::ContentBlock::Text(acp::TextContent::new("/connect"))],
                    PromptMode::Agent,
                    None,
                    None,
                    None,
                    None,
                    false,
                    None,
                    None,
                    None,
                ),
            )
            .await
            .expect("/connect must be intercepted instead of waiting on the sampler");
            assert!(result.is_ok(), "command should end cleanly: {result:?}");
            tokio::task::yield_now().await;

            assert!(
                surfaced
                    .lock()
                    .iter()
                    .any(|(text, host_turn)| text.contains("No accounts configured") && *host_turn),
                "/connect output must arrive as a display-only ACP agent message chunk"
            );
            let mut saw_host_user_echo = false;
            while let Ok(message) = persistence_rx.try_recv() {
                if let PersistenceMsg::Update(crate::session::storage::SessionUpdate::Acp(
                    notification,
                )) = message
                {
                    match notification.update {
                        acp::SessionUpdate::UserMessageChunk(chunk) => {
                            saw_host_user_echo = true;
                            assert!(
                                crate::session::storage::is_host_turn_chunk(&chunk),
                                "/connect input must be marked display-only so replay never sends it to the sampler"
                            );
                        }
                        acp::SessionUpdate::AgentMessageChunk(_) => {}
                        _ => {}
                    }
                }
            }
            assert!(saw_host_user_echo, "expected a display-only command echo");

            const SECRET_SENTINEL: &str = "CONNECT_SECRET_SENTINEL_791";
            let add_command = format!(
                "/connect add redaction-account openai {SECRET_SENTINEL} \
                 https://example.invalid/v1 test-model"
            );
            let result = tokio::time::timeout(
                std::time::Duration::from_secs(5),
                actor.handle_prompt(
                    "connect-command-secret-test",
                    vec![acp::ContentBlock::Text(acp::TextContent::new(add_command))],
                    PromptMode::Agent,
                    None,
                    None,
                    None,
                    None,
                    false,
                    None,
                    None,
                    None,
                ),
            )
            .await
            .expect("/connect add with explicit models must not wait on discovery");
            assert!(result.is_ok(), "account add should end cleanly: {result:?}");
            tokio::task::yield_now().await;

            assert!(
                surfaced
                    .lock()
                    .iter()
                    .all(|(text, _)| !text.contains(SECRET_SENTINEL)),
                "credential must never be echoed in visible command output"
            );
            assert!(
                surfaced.lock().iter().all(|(_, host_turn)| *host_turn),
                "all /connect output must remain display-only"
            );
            let mut saw_redacted_echo = false;
            while let Ok(message) = persistence_rx.try_recv() {
                if let PersistenceMsg::Update(crate::session::storage::SessionUpdate::Acp(
                    notification,
                )) = message
                {
                    match notification.update {
                        acp::SessionUpdate::UserMessageChunk(chunk) => {
                            assert!(
                                crate::session::storage::is_host_turn_chunk(&chunk),
                                "/connect add input must remain display-only"
                            );
                            if let acp::ContentBlock::Text(text) = &chunk.content {
                                assert!(
                                    !text.text.contains(SECRET_SENTINEL),
                                    "credential must never enter session update history"
                                );
                                if text.text.contains("/connect add <credentials redacted>") {
                                    saw_redacted_echo = true;
                                }
                            }
                        }
                        acp::SessionUpdate::AgentMessageChunk(chunk) => {
                            assert!(
                                crate::session::storage::is_host_turn_chunk(&chunk),
                                "/connect add output must remain display-only"
                            );
                            if let acp::ContentBlock::Text(text) = &chunk.content {
                                assert!(
                                    !text.text.contains(SECRET_SENTINEL),
                                    "credential must never enter persisted command output"
                                );
                            }
                        }
                        _ => {}
                    }
                }
            }
            assert!(
                saw_redacted_echo,
                "session history must retain only the redacted command marker"
            );

            // SAFETY: paired with the serialized set_var above.
            unsafe { std::env::remove_var("GROK_HOME") };
        })
        .await;
}
