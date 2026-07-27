//! Auxiliary model-call concern for `SessionActor`: side questions, recap
//! generation, and AI-suggest.

use super::*;

use crate::remote::DEFAULT_CONTEXT_WINDOW;

/// One healthy inference route that may serve the recap side-call.
///
/// Keep this type private and deliberately avoid `Debug`: `SamplingConfig`
/// carries the route credential.
struct RecapRoute {
    route_id: String,
    config: SamplingConfig,
    is_fallback: bool,
}

/// Metadata for the exact request most recently sent to a recap route.
///
/// The persistence schema predates account routing, so the route ID itself is
/// process-local only. All on-disk fields (`model`, request IDs, timestamp, and
/// request items) come from this final attempted request.
struct RecapAttempt {
    route_id: String,
    is_fallback: bool,
    model: String,
    items: Vec<ConversationItem>,
    x_grok_req_id: String,
    x_grok_conv_id: String,
    started_at: String,
}

impl RecapAttempt {
    fn new(route: &RecapRoute, items: &[ConversationItem]) -> Self {
        Self {
            route_id: route.route_id.clone(),
            is_fallback: route.is_fallback,
            model: route.config.model.clone(),
            items: items.to_vec(),
            x_grok_req_id: format!("xai-recap-{}", uuid::Uuid::new_v4()),
            x_grok_conv_id: format!("recap-{}", uuid::Uuid::new_v4()),
            started_at: chrono::Utc::now().to_rfc3339(),
        }
    }

    /// Build the tool-free side-call from the same values persisted later.
    fn request(&self, parent_session_id: &str) -> ConversationRequest {
        ConversationRequest {
            items: self.items.clone(),
            tools: vec![],
            hosted_tools: vec![],
            tool_choice: None,
            model: Some(self.model.clone()),
            temperature: None,
            x_grok_conv_id: Some(self.x_grok_conv_id.clone()),
            x_grok_req_id: Some(self.x_grok_req_id.clone()),
            x_grok_session_id: Some(parent_session_id.to_owned()),
            x_grok_agent_id: Some(xai_grok_telemetry::id::agent_id()),
            prompt_cache_key: Some(parent_session_id.to_owned()),
            ..Default::default()
        }
    }
}

fn recap_context_window(routes: &[RecapRoute]) -> u64 {
    routes
        .iter()
        .map(|route| {
            let configured = if route.config.context_window == 0 {
                DEFAULT_CONTEXT_WINDOW
            } else {
                route.config.context_window
            };
            if route.config.transport
                == xai_grok_sampling_types::InferenceTransport::AppleFoundationModels
            {
                // Current Apple Foundation Models expose a 4K window. Keep the
                // native route safe even if a custom account lacks catalog
                // metadata and inherited the primary route's larger window.
                configured.min(4_096)
            } else {
                configured
            }
        })
        .min()
        .unwrap_or(DEFAULT_CONTEXT_WINDOW)
}

fn recap_must_strip_reasoning(routes: &[RecapRoute]) -> bool {
    routes
        .iter()
        .any(|route| route.config.api_backend == xai_grok_sampling_types::ApiBackend::Messages)
}

fn prepare_recap_route_config(
    mut config: SamplingConfig,
    idle_timeout: std::time::Duration,
) -> SamplingConfig {
    // Account fallback owns the route-level retry. A private auxiliary sampler
    // must return a quota/rate error promptly so the next healthy route can run.
    config.max_retries = Some(1);
    config.idle_timeout_secs = Some(idle_timeout.as_secs());
    config.doom_loop_recovery = None;
    // `reconstruct_full_config` derives this cap from the untrimmed session
    // usage. At the context boundary it may be `1`, even though the recap
    // request was just trimmed to a safe input budget. Leave the auxiliary
    // output cap unset so proxy-injected reasoning budgets remain valid.
    config.max_completion_tokens = None;
    config
}

impl SessionActor {
    /// Handle a /btw side question — single-turn model call using the
    /// parent session's full context.
    ///
    /// Approach:
    /// - Keeps the parent's system prompt (conversation[0]) intact
    /// - Passes the full conversation history (including tool calls/results)
    /// - Includes tool definitions so the model knows capabilities
    /// - Wraps the question in a `<system-reminder>` block in a user message
    /// - Single turn, no tool execution
    ///
    /// Generates a unique btw session ID and persists the result to
    /// `btw_history.jsonl` in the session folder.
    pub(super) async fn handle_side_question(&self, question: &str) -> Result<String, String> {
        let btw_session_id = format!("btw-{}", uuid::Uuid::new_v4());
        let parent_session_id = self.session_info.id.to_string();
        let asked_at = chrono::Utc::now();

        let sampling_client = self
            .prepare_chat_completion(false)
            .await
            .map_err(|e| format!("failed to prepare client: {e}"))?;

        // Full conversation snapshot including system prompt, tool calls, and results.
        // Strip reasoning/thinking blocks from assistant items so we don't send
        // `ContentBlock::Thinking` without a top-level `thinking` config. The
        // Anthropic Messages API rejects requests that include thinking blocks in
        // messages but omit the `thinking` parameter.
        let mut items: Vec<ConversationItem> =
            xai_chat_state::compaction_utils::strip_reasoning_blocks(
                self.chat_state_handle.get_conversation().await,
            );

        // /btw fires mid-turn, so the snapshot may end with an assistant
        // message whose tool_calls have no matching ToolResult yet. The
        // Anthropic Messages API rejects this with "tool_use ids were found
        // without tool_result blocks". Truncate the trailing incomplete
        // assistant+tool_result run.
        while let Some(last) = items.last() {
            match last {
                ConversationItem::Assistant(a) if !a.tool_calls.is_empty() => {
                    items.pop();
                }
                ConversationItem::ToolResult(_) => {
                    items.pop();
                }
                _ => break,
            }
        }

        // Wrap the question in a <system-reminder> user message.
        let tag = self.reminder_wrapper_tag();
        let wrapped_question = format!(
            "<{tag}>This is a side question from the user. \
             You must answer this question directly in a single response.\n\n\
             IMPORTANT CONTEXT:\n\
             - You are a separate, lightweight agent spawned to answer this one question\n\
             - The main agent is NOT interrupted - it continues working independently in the background\n\
             - You share the conversation context but are a completely separate instance\n\
             - Do NOT reference being interrupted or what you were \"previously doing\" - that framing is incorrect\n\n\
             CRITICAL CONSTRAINTS:\n\
             - You have NO tools available - you cannot read files, run commands, search, or take any actions\n\
             - This is a one-off response - there will be no follow-up turns\n\
             - You can ONLY provide information based on what you already know from the conversation context\n\
             - NEVER say things like \"Let me try...\", \"I'll now...\", \"Let me check...\", or promise to take any action\n\
             - If you don't know the answer, say so - do not offer to look it up or investigate\n\n\
             Simply answer the question with the information you have.</{tag}>\n\n\
             {question}"
        );
        items.push(ConversationItem::user(wrapped_question));

        let tool_definitions = self.prepare_tool_definitions().await;
        let tool_specs: Vec<ToolSpec> = tool_definitions.into_iter().map(ToolSpec::from).collect();

        let model = self
            .chat_state_handle
            .get_sampling_config()
            .await
            .map(|c| c.model)
            .unwrap_or_default();

        let persist = |answer: String, success: bool, error: Option<String>| {
            let _ = self.notifications.persistence_tx.send(PersistenceMsg::Btw(
                crate::session::persistence::BtwEntry {
                    btw_session_id: btw_session_id.clone(),
                    parent_session_id: parent_session_id.clone(),
                    asked_at,
                    question: question.to_string(),
                    answer,
                    model: model.clone(),
                    success,
                    error,
                },
            ));
        };

        // Don't set temperature explicitly — cli-chat-proxy may inject
        // `thinking` config via request_defaults for thinking-enabled models,
        // Anthropic requires temperature == 1 when thinking is enabled.
        // Leaving it None lets the provider defaults apply correctly.
        let request = ConversationRequest {
            items,
            tools: tool_specs,
            model: Some(model.clone()),
            temperature: None,
            x_grok_conv_id: Some(btw_session_id.clone()),
            x_grok_req_id: Some(format!("xai-btw-{}", uuid::Uuid::new_v4())),
            x_grok_session_id: Some(parent_session_id.clone()),
            x_grok_agent_id: Some(xai_grok_telemetry::id::agent_id()),
            ..Default::default()
        };

        let response = sampling_client
            .conversation_collect(request)
            .await
            .map_err(|e| {
                let msg = format!("side question model call failed: {e}");
                persist(String::new(), false, Some(msg.clone()));
                msg
            })?;
        let content = response.assistant_text();

        if content.is_empty() {
            persist(String::new(), false, Some("No response from model".into()));
            return Err("No response from model".to_string());
        }
        persist(content.clone(), true, None);
        Ok(content)
    }

    /// Generate a session recap and broadcast it via
    /// [`SessionUpdate::SessionRecap`](crate::extensions::notification::SessionUpdate::SessionRecap).
    ///
    /// Snapshots the conversation, appends a single recap instruction turn
    /// (reusing the prompt prefix verbatim so the provider cache stays warm),
    /// makes one tool-free model call, and emits the cleaned one-line summary
    /// for display only. It never mutates the conversation.
    ///
    /// Best-effort: a failed or empty generation is logged and dropped — a
    ///
    /// missing recap must never disrupt the session.
    pub(super) async fn handle_recap(&self, auto: bool) {
        use crate::session::helpers::session_recap;

        // Snapshot before the first await so a prompt accepted while we await
        // the conversation reads as bumped-after-capture and cancels this recap.
        let recap_epoch = self.recap_epoch.get();

        let conversation = self.chat_state_handle.get_conversation().await;
        let main_turns = session_recap::main_turn_count(&conversation);

        let stored = self.last_recap_main_turn.get();
        let last = if stored > main_turns {
            let healed = main_turns.saturating_sub(1);
            self.last_recap_main_turn.set(healed);
            healed
        } else {
            stored
        };

        const RECAP_MIN_IDLE_MS: i64 = 3 * 60 * 1000;
        let last_ms = self
            .last_api_request_at
            .load(std::sync::atomic::Ordering::Relaxed);
        let idle_ms = chrono::Utc::now().timestamp_millis() - last_ms;
        let idle_ok = last_ms != 0 && idle_ms >= RECAP_MIN_IDLE_MS;

        if let Err(reason) = session_recap::recap_gate(main_turns, last, auto, idle_ok) {
            tracing::debug!(auto, main_turns, last, reason, "skipping recap");
            // A manual `/recap` shows a loading spinner; tell the client there
            // is nothing to recap so it can clear it (auto shows none).
            if !auto {
                self.emit_recap_unavailable().await;
            }
            return;
        }

        // Serialize recap work: watermark alone cannot exclude concurrent manual
        // re-recaps once last == main_turns (in-flight or finished).
        if self.recap_in_flight.get() {
            tracing::debug!(auto, main_turns, "skipping recap: another recap in flight");
            if !auto {
                self.emit_recap_unavailable().await;
            }
            return;
        }
        self.recap_in_flight.set(true);
        // Clear in-flight on every exit. Automatic failures advance the
        // watermark for this main turn so the idle timer cannot issue the same
        // full-context request hundreds of times against an unavailable
        // account. A later main turn is still eligible, and manual `/recap`
        // remains retryable at any time.
        let clear_in_flight = || self.recap_in_flight.set(false);

        // Rebuild the primary route after refreshing session credentials. Recap
        // uses a private sampler actor for every transport, including native
        // Apple Foundation Models; no `native://` URL reaches the HTTP client.
        self.refresh_token_if_expired().await;
        let primary_config = self.reconstruct_full_config().await;
        let route_plan = crate::accounts::AccountManager::load()
            .map(|manager| {
                manager.runtime_route_plan(
                    &primary_config.base_url,
                    &primary_config.model,
                    primary_config.api_key.as_deref(),
                )
            })
            .unwrap_or_else(|_| crate::accounts::RuntimeRoutePlan {
                primary: None,
                primary_key: crate::accounts::secret_free_primary_key(
                    &primary_config.base_url,
                    &primary_config.model,
                ),
                start_with_primary: true,
                fallback_routes: Vec::new(),
            });
        if route_plan.is_exhausted() {
            tracing::warn!(auto, "recap: no healthy model route is currently available");
            if auto {
                self.last_recap_main_turn.set(main_turns);
            }
            clear_in_flight();
            if !auto {
                self.emit_recap_unavailable().await;
            }
            return;
        }

        let primary_key = route_plan.primary_key.clone();
        let mut routes = Vec::new();
        if route_plan.start_with_primary {
            routes.push(RecapRoute {
                route_id: route_plan
                    .primary
                    .as_ref()
                    .map_or_else(|| primary_key.clone(), |route| route.route_id.clone()),
                config: prepare_recap_route_config(primary_config, self.inference_idle_timeout),
                is_fallback: false,
            });
        }
        for route in route_plan.fallback_routes {
            // The planner filtered cooldowns already, but route health is
            // process-global and may change while the async configs are built.
            if !crate::accounts::route_is_available(&route.route_id) {
                continue;
            }
            let config = self.stable_sampler_config_for_account_route(&route).await;
            routes.push(RecapRoute {
                route_id: route.route_id,
                config: prepare_recap_route_config(config, self.inference_idle_timeout),
                is_fallback: true,
            });
        }
        if routes.is_empty() {
            tracing::warn!(
                auto,
                "recap: all planned model routes entered cooldown before sampling"
            );
            if auto {
                self.last_recap_main_turn.set(main_turns);
            }
            clear_in_flight();
            if !auto {
                self.emit_recap_unavailable().await;
            }
            return;
        }

        let tag = self.reminder_wrapper_tag();
        // A single request shape must remain valid on every candidate. Use the
        // smallest route window and strip reasoning if any candidate speaks the
        // strict Anthropic Messages protocol.
        let strip_reasoning = recap_must_strip_reasoning(&routes);
        let context_window = recap_context_window(&routes);
        let items =
            session_recap::budget_recap_items(conversation, tag, strip_reasoning, context_window);

        // Leave BOTH temperature and max_output_tokens unset: a proxy may
        // inject a thinking budget, and a recap-level token cap below that
        // budget can produce an empty answer.
        let (event_tx, _event_rx) = tokio::sync::mpsc::unbounded_channel();
        let sampler = xai_grok_sampler::SamplerActor::spawn(
            routes[0].config.clone(),
            xai_grok_sampler::RetryPolicy {
                max_retries: 1,
                rate_limit_retry_threshold: 1,
                retry_only_before_output: true,
            },
            event_tx,
        );
        let parent_session_id = self.session_info.id.to_string();
        let mut successful_attempt = None;
        let mut final_failure = None;

        for (route_index, route) in routes.iter().enumerate() {
            if self.recap_was_cancelled(recap_epoch) {
                break;
            }
            if !crate::accounts::route_is_available(&route.route_id) {
                continue;
            }
            sampler.update_config(route.config.clone());
            let attempt = RecapAttempt::new(route, &items);
            let request = attempt.request(&parent_session_id);
            match sampler
                .submit_and_collect(xai_grok_sampler::RequestId::random(), request)
                .await
            {
                Ok((response, _metrics)) => {
                    successful_attempt = Some((response, attempt));
                    break;
                }
                Err(error) => {
                    let info = xai_grok_sampler::SamplingErrorInfo::from(&error);
                    let failover_reason = crate::fallback::runtime_failover_reason(&info);
                    // Do not write provider response bodies into the general
                    // session log. The exact final error remains in the manual
                    // diagnostic artifact below.
                    tracing::warn!(
                        auto,
                        route_index,
                        route_kind = if route.is_fallback {
                            "fallback"
                        } else {
                            "primary"
                        },
                        error_kind = info.kind.as_str(),
                        status_code = ?info.status_code,
                        failover_reason = ?failover_reason.map(|reason| reason.as_str()),
                        "recap: model route failed"
                    );
                    let error_text = error.to_string();
                    final_failure = Some((attempt, error_text));
                    if let Some(reason) = failover_reason {
                        crate::accounts::mark_route_cooldown(
                            &route.route_id,
                            reason.as_str(),
                            info.retry_after_secs,
                        );
                        continue;
                    }
                    break;
                }
            }
        }

        let (response, final_attempt) = match successful_attempt {
            Some(success) => success,
            None => {
                if let Some((attempt, error)) = final_failure {
                    self.persist_recap_request_artifact(
                        attempt.items,
                        &attempt.model,
                        auto,
                        strip_reasoning,
                        tag,
                        &attempt.x_grok_req_id,
                        &attempt.x_grok_conv_id,
                        attempt.started_at,
                        None,
                        None,
                        Some(&error),
                    );
                }
                if self.recap_was_cancelled(recap_epoch) {
                    self.drop_recap_after_cancel(auto).await;
                    return;
                }
                if auto {
                    self.last_recap_main_turn.set(main_turns);
                }
                clear_in_flight();
                if !auto {
                    self.emit_recap_unavailable().await;
                }
                return;
            }
        };
        let chat_history_for_artifact = final_attempt.items.clone();
        let model = final_attempt.model.clone();
        let x_grok_req_id = final_attempt.x_grok_req_id.clone();
        let x_grok_conv_id = final_attempt.x_grok_conv_id.clone();
        let started_at = final_attempt.started_at.clone();

        let raw_response = response.assistant_text();
        let summary = session_recap::clean_recap_text(&raw_response);
        if summary.is_empty() {
            tracing::debug!("recap: model returned empty summary");
            self.persist_recap_request_artifact(
                chat_history_for_artifact,
                &model,
                auto,
                strip_reasoning,
                tag,
                &x_grok_req_id,
                &x_grok_conv_id,
                started_at,
                None,
                Some(raw_response.as_str()).filter(|s| !s.is_empty()),
                Some("empty summary after clean_recap_text"),
            );
            if auto {
                self.last_recap_main_turn.set(main_turns);
            }
            clear_in_flight();
            // A manual `/recap` shows a loading spinner; clear it when empty.
            if !auto {
                self.emit_recap_unavailable().await;
            }
            return;
        }
        if final_attempt.is_fallback {
            crate::accounts::mark_route_success(&primary_key, &final_attempt.route_id);
        }

        // New prompt while generating: keep artifact, skip display, leave watermark.
        // Applies to manual `/recap` too: spinner-less clients (e.g. Grok
        // Desktop) would otherwise append the late recap mid-turn.
        if self.recap_was_cancelled(recap_epoch) {
            tracing::info!(
                auto,
                recap_epoch,
                current_epoch = self.recap_epoch.get(),
                "session recap cancelled (new prompt while generating; not shown)"
            );
            self.persist_recap_request_artifact(
                chat_history_for_artifact,
                &model,
                auto,
                strip_reasoning,
                tag,
                &x_grok_req_id,
                &x_grok_conv_id,
                started_at,
                Some(summary.as_str()),
                Some(raw_response.as_str()),
                Some("cancelled: new prompt while recap generating"),
            );
            self.drop_recap_after_cancel(auto).await;
            return;
        }

        // Auto long-tail: save artifact, do not show. Manual always shows.
        if auto && session_recap::should_suppress_auto_recap_display(&raw_response, &summary) {
            tracing::info!(
                raw_bytes = raw_response.len(),
                summary_bytes = summary.len(),
                "session recap suppressed (auto long-tail; artifact saved, not shown)"
            );
            self.persist_recap_request_artifact(
                chat_history_for_artifact,
                &model,
                auto,
                strip_reasoning,
                tag,
                &x_grok_req_id,
                &x_grok_conv_id,
                started_at,
                Some(summary.as_str()),
                Some(raw_response.as_str()),
                Some("auto recap suppressed: long-tail output not shown"),
            );
            // Commit watermark only if still live (no await between check and mark).
            let _ = self.try_commit_recap(recap_epoch, main_turns);
            return;
        }

        tracing::info!(auto, chars = summary.len(), "session recap generated");
        self.persist_recap_request_artifact(
            chat_history_for_artifact,
            &model,
            auto,
            strip_reasoning,
            tag,
            &x_grok_req_id,
            &x_grok_conv_id,
            started_at,
            Some(summary.as_str()),
            Some(raw_response.as_str()),
            None,
        );
        // Final cancel check immediately before mark+emit (no await between).
        if !self.try_commit_recap(recap_epoch, main_turns) {
            if !auto {
                self.emit_recap_unavailable().await;
            }
            return;
        }
        self.send_xai_notification(
            crate::extensions::notification::SessionUpdate::SessionRecap { summary, auto },
        )
        .await;
    }

    /// Invalidate in-flight recap (real user prompt at queue time / turn start).
    pub(crate) fn cancel_pending_recap_for_new_prompt(&self) {
        self.recap_epoch.set(self.recap_epoch.get().wrapping_add(1));
    }

    /// Whether `epoch` is stale because a newer prompt started.
    pub(crate) fn recap_was_cancelled(&self, epoch: u64) -> bool {
        self.recap_epoch.get() != epoch
    }

    /// If still live, advance watermark and clear in-flight; else clear only.
    /// Returns whether the recap may emit (or count as done for suppress).
    pub(crate) fn try_commit_recap(&self, recap_epoch: u64, main_turns: usize) -> bool {
        if self.recap_was_cancelled(recap_epoch) {
            self.recap_in_flight.set(false);
            false
        } else {
            self.last_recap_main_turn.set(main_turns);
            self.recap_in_flight.set(false);
            true
        }
    }

    /// Cancel-branch cleanup after generation: clear in-flight; manual clients
    /// get `SessionRecapUnavailable` so their spinner can clear.
    pub(crate) async fn drop_recap_after_cancel(&self, auto: bool) {
        self.recap_in_flight.set(false);
        if !auto {
            self.emit_recap_unavailable().await;
        }
    }

    /// Persist a recap request artifact for offline prompt / garble analysis.
    /// Writes `{session_dir}/recap_requests/{request_id}.json` containing the
    /// exact `ConversationItem` list sent to the model plus the cleaned
    /// summary and raw assistant text (or error). Rides on the post-turn
    /// session archive to cloud storage like compaction request artifacts.
    /// Best-effort: send-failures are logged at `warn` and never surfaced —
    /// clear the loading spinner it is showing instead of animating forever.
    /// a missing artifact must never disrupt recap display.
    #[allow(clippy::too_many_arguments)]
    fn persist_recap_request_artifact(
        &self,
        chat_history: Vec<ConversationItem>,
        model: &str,
        auto: bool,
        strip_reasoning: bool,
        reminder_tag: &str,
        x_grok_req_id: &str,
        x_grok_conv_id: &str,
        started_at: String,
        summary: Option<&str>,
        raw_response: Option<&str>,
        error: Option<&str>,
    ) {
        use crate::extensions::notification::RecapRequestFile;
        use crate::session::persistence::PersistenceMsg;

        // Automatic recaps may carry nearly the whole conversation. Persisting
        // every idle diagnostic by default caused one failed session to write
        // hundreds of identical files. Manual diagnostics remain available;
        // raw automatic capture is an explicit privacy/storage opt-in.
        if auto && std::env::var("BANDICOT_CAPTURE_RAW_RECAP").as_deref() != Ok("1") {
            tracing::debug!(
                session_id = %self.session_info.id.0,
                "raw automatic recap capture disabled; set \
                 BANDICOT_CAPTURE_RAW_RECAP=1 to opt in"
            );
            return;
        }

        let artifact = RecapRequestFile {
            schema_version: 1,
            request_id: uuid::Uuid::new_v4().to_string(),
            created_at: started_at,
            trigger: if auto { "auto" } else { "manual" }.to_owned(),
            model: model.to_owned(),
            x_grok_req_id: x_grok_req_id.to_owned(),
            x_grok_conv_id: x_grok_conv_id.to_owned(),
            strip_reasoning,
            reminder_tag: reminder_tag.to_owned(),
            chat_history,
            summary: summary.map(str::to_owned),
            raw_response: raw_response.map(str::to_owned),
            error: error.map(str::to_owned),
        };

        if self
            .notifications
            .persistence_tx
            .send(PersistenceMsg::RecapRequest(artifact))
            .is_err()
        {
            tracing::warn!(
                session_id = %self.session_info.id.0,
                "Failed to send recap request artifact to persistence channel"
            );
        }
    }

    /// Tell the live client that a manual `/recap` produced no recap, so it can
    ///
    /// Only the manual path shows a spinner, so callers gate this on `!auto`.
    async fn emit_recap_unavailable(&self) {
        self.send_xai_notification(
            crate::extensions::notification::SessionUpdate::SessionRecapUnavailable,
        )
        .await;
    }

    /// Handle an AI-powered shell command suggestion request.
    /// Builds a minimal prompt from the prefix and CWD, calls the sampler
    ///
    /// with low temperature and small max_tokens, and returns the suggestion.
    pub(super) async fn handle_ai_suggest(
        &self,
        prefix: &str,
        cwd: &str,
        model_override: Option<&str>,
    ) -> Option<String> {
        let sampling_client = self.prepare_chat_completion(false).await.ok()?;

        let system = "You are a shell command autocomplete engine. \
            Given a partial command, output ONLY the completed command. \
            No explanation, no markdown, no quotes. Just the raw command.";

        let user_msg = format!("CWD: {cwd}\nPartial command: {prefix}");

        let items = vec![
            ConversationItem::system(system.to_owned()),
            ConversationItem::user(user_msg),
        ];

        let model = match model_override {
            Some(m) => m.to_owned(),
            None => "grok-build".to_owned(),
        };

        let request = ConversationRequest {
            items,
            tools: vec![],
            model: Some(model),
            temperature: Some(0.1),
            max_output_tokens: Some(50),
            ..Default::default()
        };

        let request_id = xai_grok_sampler::RequestId::random();
        let idle_timeout = std::time::Duration::from_secs(5);

        let result = match sampling_client.api_backend() {
            crate::sampling::ApiBackend::ChatCompletions => {
                let (raw, meta) = sampling_client.conversation_stream(request).await.ok()?;
                let events =
                    xai_grok_sampler::stream_chat_completions(raw, meta, request_id, idle_timeout);
                xai_grok_sampler::collect_response(events).await
            }
            crate::sampling::ApiBackend::Responses => {
                let (raw, meta, doom_loop) = sampling_client
                    .conversation_stream_responses(request)
                    .await
                    .ok()?;
                let events = xai_grok_sampler::stream_responses(
                    raw,
                    meta,
                    request_id,
                    idle_timeout,
                    doom_loop,
                );
                xai_grok_sampler::collect_response(events).await
            }
            crate::sampling::ApiBackend::Messages => {
                let (raw, meta) = sampling_client
                    .conversation_stream_messages(request)
                    .await
                    .ok()?;
                let events = xai_grok_sampler::stream_messages(raw, meta, request_id, idle_timeout);
                xai_grok_sampler::collect_response(events).await
            }
        };

        match result {
            Ok((response, _metrics)) => {
                let text = response.assistant_text();
                if text.is_empty() { None } else { Some(text) }
            }
            Err(e) => {
                tracing::debug!(error = %e.message, "AI suggest inference failed");
                None
            }
        }
    }

    /// Predict the user's likely next prompt for tab-autocomplete ghost text.
    /// Fired by the client after a turn completes. Builds a compact text-only
    /// transcript of the recent conversation (see
    /// [`prompt_suggest::build_transcript`]) and makes one tool-free model
    /// call. The model is resolved by
    /// [`prompt_suggest::effective_suggest_model`]: env
    /// (`GROK_PROMPT_SUGGESTIONS_MODEL`) > `[models] prompt_suggestion`
    /// (config.toml) > remote `prompt_suggestion_model` (remote settings) >
    /// (config.toml) > remote `prompt_suggestion_model` (remote settings) >
    /// [`prompt_suggest::DEFAULT_SUGGEST_MODEL`] (`grok-build-0.1`). Every
    /// tier except env is catalog-guarded against this shell's own model
    /// catalog — when the effective model is not sampleable here (e.g.
    /// `grok-build-0.1` for OAuth users) the request is **skipped
    /// entirely** instead of fired doomed. The session model is never used:
    /// a per-turn background call must stay on the small model.
    /// Temperature, max_output_tokens, and
    /// reasoning_effort are left unset — mirrors [`Self::handle_recap`]: the
    /// proxy may inject provider defaults, a small token cap silently empties
    /// a reasoning model's response, and some models (e.g. `grok-build`)
    /// reject an explicit `reasoningEffort` with a 400. Output is filtered
    /// through [`prompt_suggest::sanitize_suggestion`]; any failure returns
    /// through [`prompt_suggest::sanitize_suggestion`]; any failure returns
    /// `None`.
    pub(super) async fn handle_suggest_prompt(
        &self,
        model_override: Option<&str>,
    ) -> Option<String> {
        use crate::session::helpers::prompt_suggest;

        let pin = self.models_manager.prompt_suggest_model_pin();
        let Some(model) = prompt_suggest::effective_suggest_model(&pin, model_override, |m| {
            self.models_manager.model_in_catalog(m)
        }) else {
            tracing::debug!(
                pin = ?pin,
                client_hint = ?model_override,
                "prompt suggest: effective model not in catalog; skipping request"
            );
            return None;
        };

        let conversation = self.chat_state_handle.get_conversation().await;
        let Some(transcript) = prompt_suggest::build_transcript(&conversation) else {
            tracing::debug!(
                items = conversation.len(),
                "prompt suggest: no usable transcript"
            );
            return None;
        };

        let sampling_client = match self.prepare_chat_completion(false).await {
            Ok(c) => c,
            Err(e) => {
                tracing::debug!(error = %e, "prompt suggest: sampling client unavailable");
                return None;
            }
        };

        tracing::debug!(
            model = %model,
            transcript_len = transcript.len(),
            "prompt suggest: requesting"
        );

        let cwd = self
            .tool_context
            .cwd
            .as_path()
            .to_string_lossy()
            .into_owned();
        let items = vec![
            ConversationItem::system(prompt_suggest::SUGGEST_PROMPT_SYSTEM.to_owned()),
            ConversationItem::user(prompt_suggest::suggest_prompt_user_message(
                &transcript,
                &cwd,
            )),
        ];

        let request = ConversationRequest {
            items,
            tools: vec![],
            model: Some(model),
            temperature: None,
            x_grok_conv_id: Some(format!("promptsuggest-{}", uuid::Uuid::new_v4())),
            x_grok_req_id: Some(format!("xai-promptsuggest-{}", uuid::Uuid::new_v4())),
            x_grok_session_id: Some(self.session_info.id.to_string()),
            x_grok_agent_id: Some(xai_grok_telemetry::id::agent_id()),
            ..Default::default()
        };

        let response = match sampling_client.conversation_collect(request).await {
            Ok(r) => r,
            Err(e) => {
                tracing::debug!(error = %e, "prompt suggest inference failed");
                return None;
            }
        };

        let raw = response.assistant_text();
        let mut suggestion = prompt_suggest::sanitize_suggestion(&raw);
        // Deterministic anti-repeat backstop: never ghost a multi-word
        // prompt the user already sent (the prompt asks the model not to,
        // but a filter guarantees it).
        if let Some(s) = &suggestion
            && prompt_suggest::is_repeat_of_user_message(s, &conversation)
        {
            tracing::debug!("prompt suggest: rejected repeat of a past user prompt");
            suggestion = None;
        }
        tracing::debug!(
            raw_preview = %xai_grok_tools::util::truncate_str(raw.trim(), 60),
            accepted = suggestion.is_some(),
            "prompt suggest: response"
        );
        suggestion
    }
}

#[cfg(test)]
mod recap_route_tests {
    use super::*;

    fn route(
        id: &str,
        model: &str,
        context_window: u64,
        api_backend: xai_grok_sampling_types::ApiBackend,
    ) -> RecapRoute {
        RecapRoute {
            route_id: id.to_owned(),
            config: SamplingConfig {
                model: model.to_owned(),
                context_window,
                api_backend,
                ..Default::default()
            },
            is_fallback: id != "primary",
        }
    }

    #[test]
    fn mixed_routes_use_smallest_known_context_window() {
        let routes = vec![
            route(
                "primary",
                "large",
                256_000,
                xai_grok_sampling_types::ApiBackend::Responses,
            ),
            route(
                "fallback",
                "small",
                4_096,
                xai_grok_sampling_types::ApiBackend::ChatCompletions,
            ),
        ];
        assert_eq!(recap_context_window(&routes), 4_096);
    }

    #[test]
    fn unknown_context_window_uses_conservative_default() {
        let routes = vec![route(
            "primary",
            "unknown",
            0,
            xai_grok_sampling_types::ApiBackend::ChatCompletions,
        )];
        assert_eq!(recap_context_window(&routes), DEFAULT_CONTEXT_WINDOW);
    }

    #[test]
    fn native_apple_route_never_budgets_above_current_native_window() {
        let mut apple = route(
            "fallback",
            "apple-foundation-models",
            256_000,
            xai_grok_sampling_types::ApiBackend::ChatCompletions,
        );
        apple.config.transport = xai_grok_sampling_types::InferenceTransport::AppleFoundationModels;
        assert_eq!(recap_context_window(&[apple]), 4_096);
    }

    #[test]
    fn any_messages_route_requires_shared_reasoning_strip() {
        let routes = vec![
            route(
                "primary",
                "responses",
                256_000,
                xai_grok_sampling_types::ApiBackend::Responses,
            ),
            route(
                "fallback",
                "messages",
                200_000,
                xai_grok_sampling_types::ApiBackend::Messages,
            ),
        ];
        assert!(recap_must_strip_reasoning(&routes));
    }

    #[test]
    fn recap_attempt_request_is_tool_free_and_metadata_matches() {
        let route = route(
            "fallback",
            "fallback-model",
            128_000,
            xai_grok_sampling_types::ApiBackend::Responses,
        );
        let items = vec![ConversationItem::user("summarize this")];
        let attempt = RecapAttempt::new(&route, &items);
        let request = attempt.request("parent-session");

        assert!(request.tools.is_empty());
        assert!(request.hosted_tools.is_empty());
        assert!(request.tool_choice.is_none());
        assert_eq!(request.model.as_deref(), Some(attempt.model.as_str()));
        assert_eq!(
            request.x_grok_req_id.as_deref(),
            Some(attempt.x_grok_req_id.as_str())
        );
        assert_eq!(
            request.x_grok_conv_id.as_deref(),
            Some(attempt.x_grok_conv_id.as_str())
        );
        assert_eq!(
            serde_json::to_value(&request.items).unwrap(),
            serde_json::to_value(&attempt.items).unwrap()
        );
    }

    #[test]
    fn recap_route_config_escalates_throttling_without_nested_retries() {
        let config = prepare_recap_route_config(
            SamplingConfig {
                max_retries: Some(15),
                doom_loop_recovery: Some(Default::default()),
                ..Default::default()
            },
            std::time::Duration::from_secs(9),
        );
        assert_eq!(config.max_retries, Some(1));
        assert_eq!(config.idle_timeout_secs, Some(9));
        assert!(config.max_completion_tokens.is_none());
        assert!(config.doom_loop_recovery.is_none());
    }
}
