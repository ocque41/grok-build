use super::*;
use anyhow::Context as _;

fn connect_model_counts(account: &crate::accounts::storage::AccountEntry) -> (usize, usize) {
    (
        account.discovered_models.len(),
        account.usable_model_count(),
    )
}

fn format_connect_account_line(
    account: &crate::accounts::storage::AccountEntry,
    index: Option<usize>,
) -> String {
    let (discovered, usable) = connect_model_counts(account);
    let position = index
        .map(|index| format!("{}. ", index + 1))
        .unwrap_or_default();
    let state = if account.enabled {
        "✓ enabled"
    } else {
        "○ disabled"
    };
    let warning = if account.enabled && usable == 0 {
        " — WARNING: enabled but has 0 usable routes"
    } else {
        ""
    };
    format!(
        "  {position}{} ({}) — {state} — {discovered} discovered, {usable} usable route(s){warning}",
        account.name,
        account.provider.as_str(),
    )
}

fn format_connect_list(manager: &crate::accounts::AccountManager) -> String {
    if !manager.has_accounts() {
        return concat!(
            "No accounts configured.\n\n",
            "Run `/connect add <name> <provider> <key>` to validate credentials and discover models.\n",
            "For providers without `/models`, use `/connect add <name> <provider> <key> [base-url] <model-a,model-b>`."
        )
        .to_owned();
    }

    let snapshot = manager.snapshot();
    let mut lines = vec![format!(
        "Connected accounts ({}/{} enabled) · schema v{} · generation {}",
        manager.enabled_count(),
        manager.total_count(),
        snapshot.version,
        snapshot.generation,
    )];
    for (index, account) in manager.accounts().iter().enumerate() {
        lines.push(format_connect_account_line(account, Some(index)));
    }
    lines.push(String::new());
    lines.push(format!(
        "Fallback chain ({} configured):",
        snapshot.fallback_chain.len()
    ));
    let fallback_routes = manager.fallback_routes();
    if fallback_routes.is_empty() {
        lines.push("  (no usable fallback routes configured)".to_owned());
    } else {
        for (index, route) in fallback_routes.iter().enumerate() {
            lines.push(format!("  {}. {}", index + 1, route.display_name()));
        }
    }
    lines.push(String::new());
    lines.push(
        "Use `/connect refresh <name>` to validate and refresh discovery, `/connect models <name> <model-a,model-b>` to set explicit routes, or `/connect fallback ...` to manage failover."
            .to_owned(),
    );
    lines.join("\n")
}

fn format_connect_model_result(
    action: &str,
    account: &crate::accounts::storage::AccountEntry,
) -> String {
    let (discovered, usable) = connect_model_counts(account);
    let warning = if account.enabled && usable == 0 {
        " WARNING: the account is enabled but has 0 usable routes. Set explicit models with `/connect models <name> <model-a,model-b>`."
    } else {
        ""
    };
    format!(
        "{action} '{}': {discovered} discovered model(s), {usable} usable route(s).{warning}",
        account.name
    )
}

async fn prepare_connect_account(
    mut account: crate::accounts::storage::AccountEntry,
) -> anyhow::Result<crate::accounts::storage::AccountEntry> {
    if !account.model_allowlist.is_empty() {
        return Ok(account);
    }
    let models = crate::accounts::providers::discover_models(&account).await?;
    if models.is_empty() {
        anyhow::bail!(
            "provider validation succeeded but returned 0 models; refusing to create a zero-route account. \
             If this provider has no `/models` endpoint, add it again with an explicit model list"
        );
    }
    account.discovered_models = models;
    account.models_refreshed_at = Some(chrono::Utc::now().to_rfc3339());
    Ok(account)
}

impl SessionActor {
    /// Execute a built-in slash command (e.g. `/compact`, `/yolo`).
    pub(super) async fn execute_builtin_slash_command(
        self: &Arc<Self>,
        action: BuiltinAction,
    ) -> PromptTurnResult {
        xai_grok_telemetry::session_ctx::log_event(xai_grok_telemetry::events::SlashCommandUsed {
            command: action.command_name().to_string(),
            args_provided: action.args_provided(),
        });
        match action {
            BuiltinAction::Compact { user_context } => {
                if let Err(error) = self.run_compact(user_context).await {
                    if Self::is_auth_compact_error(&error) {
                        return Err(self.surface_compact_auth_failure(error).await);
                    }
                    return Err(
                        acp::Error::internal_error().data(Self::safe_auto_compact_error(&error))
                    );
                }
                ok_end_turn(0, None)
            }
            BuiltinAction::ReloadPrompts => {
                let snapshot = self
                    .compaction
                    .prefire
                    .force_reload_runtime_prompt()
                    .map_err(|error| {
                        acp::Error::invalid_params()
                            .data(format!("failed to reload compaction prompt: {error}"))
                    })?;
                self.send_update(
                    acp::SessionUpdate::AgentMessageChunk(acp::ContentChunk::new(
                        acp::ContentBlock::Text(acp::TextContent::new(format!(
                            "Reloaded compaction prompt (SHA-256 {}).",
                            snapshot.sha256()
                        ))),
                    )),
                    None,
                )
                .await;
                ok_end_turn(0, None)
            }
            BuiltinAction::SetYolo { enabled } => {
                let was = self.permissions.is_yolo_mode();
                self.permissions.set_yolo_mode(enabled);
                // Report the ACTUAL state, not the request: the manager clamps a
                // requested ON to OFF under the always-approve pin, so `enabled`
                // would mis-report a turn-on (event, telemetry, and the log line)
                // that never happened.
                let actual = self.permissions.is_yolo_mode();
                if let Some(actual) = yolo_toggle_report(was, actual) {
                    self.emit_event(crate::session::events::Event::YoloToggled { enabled: actual });
                    xai_grok_telemetry::session_ctx::log_event(
                        xai_grok_telemetry::events::YoloToggled {
                            enabled: actual,
                            previous_state: was,
                            trigger: xai_grok_telemetry::events::YoloTrigger::SlashCommand,
                        },
                    );
                    tracing::info_span!(
                        "session.permission_mode_changed",
                        from_mode = crate::session::telemetry::permission_mode_label(was),
                        to_mode = crate::session::telemetry::permission_mode_label(actual),
                        trigger = "slash_command",
                        enabled = actual,
                    )
                    .in_scope(|| {});
                }
                let status = if actual { "enabled" } else { "disabled" };
                tracing::info!(
                    session_id = %self.session_info.id.0,
                    requested = enabled,
                    enabled = actual,
                    "YOLO mode {status} via /yolo slash command",
                );
                ok_end_turn(0, None)
            }
            BuiltinAction::FlushMemory => {
                if self.memory.is_enabled() {
                    let did_flush = self.run_memory_flush("slash_command", None).await;
                    if !did_flush {
                        tracing::info!(
                            session_id = %self.session_info.id.0,
                            "memory flush skipped via /flush: another flush already in progress",
                        );
                    }
                } else {
                    tracing::warn!(
                        session_id = %self.session_info.id.0,
                        "memory flush skipped via /flush: memory not enabled for this session",
                    );
                }
                ok_end_turn(0, None)
            }
            BuiltinAction::Dream => {
                // No user-visible output — intentional, matches /flush behaviour.
                if self.memory.is_enabled() {
                    self.run_dream_slash_command().await;
                } else {
                    tracing::warn!(
                        session_id = %self.session_info.id.0,
                        "dream skipped via /dream: memory not enabled for this session",
                    );
                }
                ok_end_turn(0, None)
            }
            BuiltinAction::ContextInfo => ok_end_turn(0, None),
            BuiltinAction::Fast { command } => {
                let text = self.execute_fast_command(command).await;
                self.send_slash_command_output(&text).await;
                ok_end_turn(0, None)
            }
            BuiltinAction::Ultra { args } => {
                let text = self.execute_ultra_command(&args).await;
                self.send_slash_command_output(&text).await;
                ok_end_turn(0, None)
            }
            BuiltinAction::Graph { args } => {
                if self.startup_hints.is_subagent {
                    self.send_slash_command_output(
                        "AgentGraph commands are restricted to user-facing root sessions.",
                    )
                    .await;
                    return ok_end_turn(0, None);
                }
                let cwd = std::path::Path::new(&self.session_info.cwd);
                let orchestration_config =
                    crate::agent::config::load_orchestration_config_for_cwd(Some(cwd));
                if orchestration_config.graph_enabled == Some(false) {
                    self.send_slash_command_output(
                        "AgentGraph commands are disabled by orchestration config.",
                    )
                    .await;
                    return ok_end_turn(0, None);
                }
                let backend = self.tool_context.subagent_event_tx.clone().map(|event_tx| {
                    std::sync::Arc::new(
                        xai_grok_tools::implementations::grok_build::task::backend::ChannelBackend::new(event_tx),
                    )
                        as std::sync::Arc<
                            dyn xai_grok_tools::implementations::grok_build::task::backend::SubagentBackend,
                        >
                });
                let text = crate::control_plane::agent_graph::graph_command_output_with_backend(
                    &args,
                    cwd,
                    Some(self.session_info.id.0.as_ref()),
                    backend,
                    Some(self.models_manager.clone()),
                )
                .await;
                self.send_slash_command_output(&text).await;
                ok_end_turn(0, None)
            }
            BuiltinAction::Swarm { args } => {
                if self.startup_hints.is_subagent {
                    self.send_slash_command_output(
                        "Swarm commands are restricted to user-facing root sessions.",
                    )
                    .await;
                    return ok_end_turn(0, None);
                }
                let cwd = std::path::Path::new(&self.session_info.cwd);
                let orchestration_config =
                    crate::agent::config::load_orchestration_config_for_cwd(Some(cwd));
                if orchestration_config.swarm_enabled == Some(false) {
                    self.send_slash_command_output(
                        "Swarm commands are disabled by orchestration config.",
                    )
                    .await;
                    return ok_end_turn(0, None);
                }
                let backend = self.tool_context.subagent_event_tx.clone().map(|event_tx| {
                    std::sync::Arc::new(
                        xai_grok_tools::implementations::grok_build::task::backend::ChannelBackend::new(event_tx),
                    )
                        as std::sync::Arc<
                            dyn xai_grok_tools::implementations::grok_build::task::backend::SubagentBackend,
                        >
                });
                let text = crate::control_plane::agent_graph::swarm_command_output_with_backend(
                    &args,
                    cwd,
                    Some(self.session_info.id.0.as_ref()),
                    backend,
                    orchestration_config.live_swarm_enabled.unwrap_or(false),
                    Some(self.models_manager.clone()),
                )
                .await;
                self.send_slash_command_output(&text).await;
                ok_end_turn(0, None)
            }
            BuiltinAction::HooksTrust => {
                let msg = match Self::do_hooks_trust_project(&self.session_info.cwd) {
                    Ok(root) => {
                        xai_grok_telemetry::session_ctx::log_event(
                            xai_grok_telemetry::events::HookTrusted { success: true },
                        );
                        format!("Trusted: {}.", root.display())
                    }
                    Err(e) => {
                        xai_grok_telemetry::session_ctx::log_event(
                            xai_grok_telemetry::events::HookTrusted { success: false },
                        );
                        e
                    }
                };
                self.send_host_turn_slash_command_output(&msg).await;
                ok_end_turn(0, None)
            }
            BuiltinAction::HooksList => {
                let text = match &*self.hook_registry.borrow() {
                    Some(registry) => {
                        let hooks = registry.all_hooks();
                        if hooks.is_empty() {
                            "No hooks loaded for this session.".to_string()
                        } else {
                            let mut lines = vec![format!("Loaded hooks ({}):", hooks.len())];
                            for spec in &hooks {
                                let matcher_str = spec
                                    .configured_matcher
                                    .as_ref()
                                    .map(|m| format!("  matcher: {m}"))
                                    .unwrap_or_default();
                                let target = if let Some(ref cmd) = spec.command {
                                    format!("command: {}", cmd.display())
                                } else if let Some(ref url) = spec.url {
                                    format!("url: {url}")
                                } else {
                                    "target: <none>".to_string()
                                };
                                lines.push(format!(
                                    "  {}{}  {}  timeout: {}s",
                                    spec.name,
                                    matcher_str,
                                    target,
                                    spec.timeout_ms / 1000,
                                ));
                            }
                            lines.join("\n")
                        }
                    }
                    None => "No hooks loaded for this session.".to_string(),
                };
                self.send_host_turn_slash_command_output(&text).await;
                ok_end_turn(0, None)
            }
            BuiltinAction::HooksAdd { path } => {
                if path.is_empty() {
                    self.send_host_turn_slash_command_output(
                        "Usage: /hooks add <path>\nProvide a path to a hook JSON file or directory under ~/.grok/.",
                    )
                    .await;
                } else {
                    // CWE-427: Use shared add_hooks_path() which validates
                    // paths are under ~/.grok/ to prevent hook path injection.
                    match crate::config::add_hooks_path(&path) {
                        Ok(()) => {
                            xai_grok_telemetry::session_ctx::log_event(
                                xai_grok_telemetry::events::HookAdded { success: true },
                            );
                            self.send_host_turn_slash_command_output(&format!(
                                "Added hook path: {path}\n\
                                 Restart session to load hooks from this path."
                            ))
                            .await;
                        }
                        Err(e) => {
                            xai_grok_telemetry::session_ctx::log_event(
                                xai_grok_telemetry::events::HookAdded { success: false },
                            );
                            self.send_host_turn_slash_command_output(&format!(
                                "Failed to add hook path: {e}"
                            ))
                            .await;
                        }
                    }
                }
                ok_end_turn(0, None)
            }
            BuiltinAction::HooksRemove { path } => {
                if path.is_empty() {
                    self.send_host_turn_slash_command_output(
                        "Usage: /hooks-remove <path>\nProvide the path to remove from hooks-paths.",
                    )
                    .await;
                } else {
                    match crate::config::remove_hooks_path(&path) {
                        Ok(()) => {
                            xai_grok_telemetry::session_ctx::log_event(
                                xai_grok_telemetry::events::HookRemoved { success: true },
                            );
                            self.send_host_turn_slash_command_output(&format!(
                                "Removed hook path: {path}\nRestart session to stop loading hooks from this path."
                            ))
                            .await;
                        }
                        Err(e) => {
                            xai_grok_telemetry::session_ctx::log_event(
                                xai_grok_telemetry::events::HookRemoved { success: false },
                            );
                            self.send_host_turn_slash_command_output(&format!(
                                "Failed to remove hook path: {e}"
                            ))
                            .await;
                        }
                    }
                }
                ok_end_turn(0, None)
            }
            BuiltinAction::HooksUntrust => {
                let msg = match Self::do_hooks_untrust_project(&self.session_info.cwd) {
                    Ok((root, true)) => format!("Untrusted: {}.", root.display()),
                    Ok((root, false)) => format!("Not currently trusted: {}", root.display()),
                    Err(e) => e,
                };
                self.send_host_turn_slash_command_output(&msg).await;
                ok_end_turn(0, None)
            }
            BuiltinAction::PluginsList => {
                let text = match &*self.plugin_registry.borrow() {
                    Some(registry) if !registry.is_empty() => {
                        let mut lines = Vec::new();
                        for plugin in registry.list() {
                            let status = if !plugin.enabled {
                                " [disabled]"
                            } else if !plugin.trusted {
                                " [untrusted]"
                            } else {
                                ""
                            };
                            let version = plugin
                                .version
                                .as_deref()
                                .map(|v| format!(" v{v}"))
                                .unwrap_or_default();
                            lines.push(format!(
                                "  {}{} ({}{})",
                                plugin.name, version, plugin.scope, status,
                            ));
                            let mut components = Vec::new();
                            if plugin.skill_count > 0 {
                                components.push(format!("{} skills", plugin.skill_count));
                            }
                            if plugin.agent_count > 0 {
                                components.push(format!("{} agents", plugin.agent_count));
                            }
                            if plugin.has_hooks {
                                components.push(if plugin.has_inline_hooks_only {
                                    "hooks: active (inline)".into()
                                } else if plugin.trusted {
                                    "hooks: active".into()
                                } else {
                                    "hooks: blocked".into()
                                });
                            }
                            if plugin.mcp_server_count > 0 {
                                components.push(if plugin.has_inline_mcp_only {
                                    format!("{} MCP servers (inline)", plugin.mcp_server_count)
                                } else if plugin.trusted {
                                    format!("{} MCP servers", plugin.mcp_server_count)
                                } else {
                                    format!("{} MCP servers: blocked", plugin.mcp_server_count)
                                });
                            }
                            if !components.is_empty() {
                                lines.push(format!("    {}", components.join(", ")));
                            }
                            if !plugin.trusted {
                                lines.push(format!(
                                    "    Run: /plugins trust {}",
                                    plugin.root.display()
                                ));
                            }
                        }
                        format!(
                            "Installed plugins ({}):\n{}",
                            registry.len(),
                            lines.join("\n")
                        )
                    }
                    _ => "No plugins installed.".to_string(),
                };
                self.send_host_turn_slash_command_output(&text).await;
                ok_end_turn(0, None)
            }
            BuiltinAction::PluginsReload => {
                match &self.plugin_registry_handle {
                    Some(handle) => {
                        // Explicit user reload: force a full local-install re-copy.
                        let msg = self.reload_plugins_impl(handle, true).await;
                        xai_grok_telemetry::session_ctx::log_event(
                            xai_grok_telemetry::events::PluginReloaded { success: true },
                        );
                        self.send_host_turn_slash_command_output(&msg).await;
                    }
                    None => {
                        xai_grok_telemetry::session_ctx::log_event(
                            xai_grok_telemetry::events::PluginReloaded { success: false },
                        );
                        self.send_host_turn_slash_command_output(
                            "No plugin registry handle available. Start a new session to discover plugins.",
                        )
                        .await;
                    }
                }
                ok_end_turn(0, None)
            }
            BuiltinAction::PluginsTrust => {
                self.send_host_turn_slash_command_output(
                    "Trust/untrust has been replaced by enable/disable. Use /plugins enable <id> instead.",
                )
                .await;
                ok_end_turn(0, None)
            }
            BuiltinAction::SessionInfo => {
                let info = self.build_session_info().await;

                let model = info.model.unwrap_or_else(|| "unknown".to_string());
                let model_line = if let Some(ref resolved) = info.resolved_model_id {
                    if resolved != &model {
                        format!("**Model:** {} ({})", model, resolved)
                    } else {
                        format!("**Model:** {}", model)
                    }
                } else {
                    format!("**Model:** {}", model)
                };
                let model_hash_line = if crate::session::acp_types::should_show_model_fingerprint(
                    info.show_model_fingerprint,
                    &model,
                ) {
                    info.model_fingerprint
                        .as_deref()
                        .map(|fp| format!("\n\n**Model Hash:** {fp}"))
                        .unwrap_or_default()
                } else {
                    String::new()
                };

                let ctx = &info.context;
                let context_pct = xai_token_estimation::usage_percentage(ctx.used, ctx.total);

                let summary_path = crate::session::persistence::session_dir(&self.session_info)
                    .join("summary.json");
                let title = tokio::task::spawn_blocking(move || {
                    std::fs::read_to_string(&summary_path)
                        .ok()
                        .and_then(|raw| {
                            serde_json::from_str::<crate::session::persistence::Summary>(&raw).ok()
                        })
                        .map(|s| s.session_summary)
                        .filter(|s| !s.is_empty())
                })
                .await
                .ok()
                .flatten();

                let title_line = match &title {
                    Some(t) => format!("**Title:** {t}\n\n"),
                    None => String::new(),
                };

                let text = format!(
                    "{}**Session ID:** {}\n\n\
                     **Working directory:** {}\n\n\
                     {}{}\n\n\
                     **Turn:** {}\n\n\
                     **Context:** {} / {} tokens ({:.0}%)",
                    title_line,
                    self.session_info.id.0,
                    self.session_info.cwd,
                    model_line,
                    model_hash_line,
                    info.turn_index,
                    ctx.used,
                    ctx.total,
                    context_pct,
                );
                self.send_host_turn_slash_command_output(&text).await;
                ok_end_turn(0, None)
            }
            BuiltinAction::PluginsAdd { path } => {
                if path.is_empty() {
                    self.send_host_turn_slash_command_output(
                        "Usage: /plugins add <path>\n\
                         Provide the path to a plugin directory to add.",
                    )
                    .await;
                } else {
                    let resolved = {
                        let p = std::path::Path::new(&path);
                        if p.is_relative() {
                            std::path::PathBuf::from(&self.session_info.cwd).join(p)
                        } else {
                            p.to_path_buf()
                        }
                    };
                    let path_str = resolved.to_string_lossy().to_string();
                    match crate::config::add_plugin_path(&path_str) {
                        Ok(()) => {
                            xai_grok_telemetry::session_ctx::log_event(
                                xai_grok_telemetry::events::PluginAdded {
                                    source: xai_grok_telemetry::events::PluginSource::LocalPath,
                                    success: true,
                                },
                            );
                            let msg = format!("Added plugin path: {path_str}");
                            self.send_host_turn_slash_command_output(&msg).await;
                            if let Some(ref handle) = self.plugin_registry_handle {
                                let reload_msg = self.reload_plugins_impl(handle, false).await;
                                self.send_host_turn_slash_command_output(&reload_msg).await;
                            }
                        }
                        Err(e) => {
                            xai_grok_telemetry::session_ctx::log_event(
                                xai_grok_telemetry::events::PluginAdded {
                                    source: xai_grok_telemetry::events::PluginSource::LocalPath,
                                    success: false,
                                },
                            );
                            self.send_host_turn_slash_command_output(&format!(
                                "Failed to add plugin path: {e}"
                            ))
                            .await;
                        }
                    }
                }
                ok_end_turn(0, None)
            }
            BuiltinAction::PluginsRemove { path } => {
                if path.is_empty() {
                    self.send_host_turn_slash_command_output(
                        "Usage: /plugins remove <path>\n\
                         Provide the path to a plugin directory to remove.",
                    )
                    .await;
                } else {
                    let resolved = {
                        let p = std::path::Path::new(&path);
                        if p.is_relative() {
                            std::path::PathBuf::from(&self.session_info.cwd).join(p)
                        } else {
                            p.to_path_buf()
                        }
                    };
                    let path_str = resolved.to_string_lossy().to_string();
                    match crate::config::remove_plugin_path(&path_str) {
                        Ok(()) => {
                            xai_grok_telemetry::session_ctx::log_event(
                                xai_grok_telemetry::events::PluginRemoved { success: true },
                            );
                            let msg = format!("Removed plugin path: {path_str}");
                            self.send_host_turn_slash_command_output(&msg).await;
                            if let Some(ref handle) = self.plugin_registry_handle {
                                let reload_msg = self.reload_plugins_impl(handle, false).await;
                                self.send_host_turn_slash_command_output(&reload_msg).await;
                            }
                        }
                        Err(e) => {
                            xai_grok_telemetry::session_ctx::log_event(
                                xai_grok_telemetry::events::PluginRemoved { success: false },
                            );
                            self.send_host_turn_slash_command_output(&format!(
                                "Failed to remove plugin path: {e}"
                            ))
                            .await;
                        }
                    }
                }
                ok_end_turn(0, None)
            }
            BuiltinAction::PluginsInstall { source, trust } => {
                if source.is_empty() {
                    self.send_host_turn_slash_command_output(
                        "Usage: /plugins install <source>\n\
                         Source can be a git URL or local path.\n\
                         Examples:\n\
                           /plugins install https://github.com/user/my-plugin\n\
                           /plugins install https://github.com/user/repo@v1.0\n\
                           /plugins install ./local-plugin",
                    )
                    .await;
                } else {
                    let cwd = std::path::Path::new(&self.session_info.cwd);

                    if !trust {
                        let install_source =
                            xai_grok_agent::plugins::git_install::parse_install_source(
                                &source, cwd,
                            );
                        let source_desc = match &install_source {
                            xai_grok_agent::plugins::git_install::InstallSource::Git {
                                url,
                                ..
                            } => {
                                format!("remote git repo: {url}")
                            }
                            xai_grok_agent::plugins::git_install::InstallSource::Local {
                                path,
                                ..
                            } => {
                                format!("local directory: {}", path.display())
                            }
                        };
                        self.send_host_turn_slash_command_output(&format!(
                            "About to install plugin from: {source_desc}\n\
                             \n\
                             This will clone/link the source and activate all executable surfaces:\n\
                               - Hook scripts will run on tool use events\n\
                               - MCP servers will be started\n\
                               - Skills will be available to the model\n\
                             \n\
                             To proceed, re-run with --trust:\n\
                               /plugins install {source} --trust"
                        ))
                        .await;
                    } else {
                        match crate::plugin::install_plugin(&source, cwd) {
                            Ok(outcome) => {
                                for w in &outcome.warnings {
                                    tracing::warn!("{w}");
                                }
                                let kind = if outcome.is_local {
                                    xai_grok_telemetry::events::InstallKind::Local
                                } else {
                                    xai_grok_telemetry::events::InstallKind::Git
                                };
                                xai_grok_telemetry::session_ctx::log_event(
                                    xai_grok_telemetry::events::PluginInstalled {
                                        install_kind: kind,
                                        success: true,
                                        trust: true,
                                        error_category: None,
                                    },
                                );
                                tracing::info_span!(
                                    "plugin.installed",
                                    success = true,
                                    install_kind = kind.as_str(),
                                    plugin_count = outcome.plugin_names.len() as i64,
                                    plugin_name = %outcome.plugin_names.join(","),
                                )
                                .in_scope(|| {});
                                self.send_host_turn_slash_command_output(&format!(
                                    "Installed {} plugin(s) from {source}: {}\n\
                                     Run /plugins reload to activate.",
                                    outcome.plugin_names.len(),
                                    outcome.plugin_names.join(", "),
                                ))
                                .await;
                            }
                            Err(e) => {
                                let error_category = Self::classify_install_error(&e);
                                let kind = if crate::plugin::install_source_is_local(&source, cwd) {
                                    xai_grok_telemetry::events::InstallKind::Local
                                } else {
                                    xai_grok_telemetry::events::InstallKind::Git
                                };
                                tracing::info_span!(
                                    "plugin.installed",
                                    success = false,
                                    install_kind = kind.as_str(),
                                    error_category = %error_category,
                                )
                                .in_scope(|| {});
                                xai_grok_telemetry::session_ctx::log_event(
                                    xai_grok_telemetry::events::PluginInstalled {
                                        install_kind: kind,
                                        success: false,
                                        trust: true,
                                        error_category: Some(error_category),
                                    },
                                );
                                self.send_host_turn_slash_command_output(&format!(
                                    "Failed to install plugin: {e}"
                                ))
                                .await;
                            }
                        }
                    }
                }
                ok_end_turn(0, None)
            }
            BuiltinAction::PluginsUninstall { name, confirm } => {
                if name.is_empty() {
                    self.send_host_turn_slash_command_output(
                        "Usage: /plugins uninstall <name>\n\
                         Provide the name of an installed plugin to remove.",
                    )
                    .await;
                } else {
                    use crate::plugin::UninstallError;
                    match crate::plugin::uninstall_plugin(&name, confirm, false) {
                        Ok(outcome) => {
                            xai_grok_telemetry::session_ctx::log_event(
                                xai_grok_telemetry::events::PluginUninstalled {
                                    confirmed: true,
                                    success: true,
                                },
                            );
                            self.send_host_turn_slash_command_output(&format!(
                                "Uninstalled repo \"{}\" ({} plugin(s): {})",
                                outcome.repo_key,
                                outcome.removed_plugins.len(),
                                outcome.removed_plugins.join(", "),
                            ))
                            .await;
                        }
                        Err(UninstallError::NeedsConfirm {
                            name,
                            repo_key,
                            other_plugins,
                            total,
                        }) => {
                            self.send_host_turn_slash_command_output(&format!(
                                "Plugin \"{name}\" belongs to repo \"{repo_key}\" which also contains:\n\
                                 {}\n\
                                 \n\
                                 Uninstalling will remove all {total} plugin(s). To proceed:\n\
                                   /plugins uninstall {name} --confirm\n\
                                 \n\
                                 To disable a single plugin without removing the repo, add to config.toml:\n\
                                   [plugins]\n\
                                   disabled = [\"{name}\"]",
                                other_plugins.iter().map(|p| format!("  - {p}")).collect::<Vec<_>>().join("\n"),
                            ))
                            .await;
                        }
                        Err(UninstallError::NotFound { name }) => {
                            self.send_host_turn_slash_command_output(&format!(
                                "Plugin \"{name}\" not found in install registry.\n\
                                 Use /plugins list to see installed plugins."
                            ))
                            .await;
                        }
                    }
                }
                ok_end_turn(0, None)
            }
            BuiltinAction::PluginsUpdate { name } => {
                use crate::plugin::RepoUpdateOutcome;

                match crate::plugin::update_plugins(name.as_deref()) {
                    Ok(outcomes) if outcomes.is_empty() => {
                        self.send_host_turn_slash_command_output("No installed plugins to update.")
                            .await;
                    }
                    Ok(outcomes) => {
                        fn short(c: Option<&str>) -> &str {
                            c.map(|s| &s[..7.min(s.len())]).unwrap_or("?")
                        }
                        let messages: Vec<String> = outcomes
                            .iter()
                            .map(|o| match o {
                                RepoUpdateOutcome::Updated { repo_key, old_commit, new_commit } => {
                                    format!(
                                        "{repo_key}: updated ({} -> {})",
                                        short(old_commit.as_deref()),
                                        short(new_commit.as_deref()),
                                    )
                                }
                                RepoUpdateOutcome::AlreadyUpToDate { repo_key } => {
                                    format!("{repo_key}: already up to date")
                                }
                                RepoUpdateOutcome::Pinned { repo_key, ref_name } => {
                                    format!("{repo_key}: pinned to {ref_name} (use /plugins install <url>@<new-ref> to switch)")
                                }
                                RepoUpdateOutcome::LiveLocal { repo_key } => {
                                    format!("{repo_key}: local symlink (already live, no update needed)")
                                }
                                RepoUpdateOutcome::Failed { repo_key, error } => {
                                    format!("{repo_key}: update failed: {error}")
                                }
                            })
                            .collect();
                        self.send_host_turn_slash_command_output(&messages.join("\n"))
                            .await;
                    }
                    Err(e) => {
                        self.send_host_turn_slash_command_output(&format!("{e}"))
                            .await;
                    }
                }
                ok_end_turn(0, None)
            }
            BuiltinAction::Feedback { text } => self.execute_feedback_command(text).await,
            BuiltinAction::MemoryBrowse => {
                let file_infos = if let Some(ref storage) = *self.memory.storage.borrow() {
                    match storage.list_memory_files() {
                        Ok(files) => files
                            .into_iter()
                            .map(|path| {
                                let meta = match std::fs::metadata(&path) {
                                    Ok(m) => Some(m),
                                    Err(e) => {
                                        tracing::debug!(
                                            path = %path.display(),
                                            error = %e,
                                            "skipping memory file with unreadable metadata",
                                        );
                                        None
                                    }
                                };
                                crate::extensions::notification::MemoryFileInfo {
                                    source: storage.classify_source(&path).to_string(),
                                    path: path.display().to_string(),
                                    size_bytes: meta.as_ref().map(|m| m.len()).unwrap_or(0),
                                    modified_epoch_secs: meta
                                        .and_then(|m| m.modified().ok())
                                        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                                        .map(|d| d.as_secs()),
                                }
                            })
                            .collect(),
                        Err(e) => {
                            tracing::warn!(
                                session_id = %self.session_info.id.0,
                                error = %e,
                                "failed to list memory files",
                            );
                            self.send_host_turn_slash_command_output(&format!(
                                "Failed to list memory files: {e}"
                            ))
                            .await;
                            vec![]
                        }
                    }
                } else {
                    self.send_host_turn_slash_command_output(
                        "Memory is not enabled for this session.",
                    )
                    .await;
                    vec![]
                };
                tracing::info!(
                    session_id = %self.session_info.id.0,
                    file_count = file_infos.len(),
                    "memory browse: listing files",
                );
                self.send_xai_notification(XaiSessionUpdate::MemoryFiles { files: file_infos })
                    .await;
                ok_end_turn(0, None)
            }
            BuiltinAction::MemoryToggle { enabled } => {
                tracing::info!(
                    session_id = %self.session_info.id.0,
                    enabled,
                    "memory toggle via /memory slash command",
                );
                let msg = if enabled && !self.memory.is_enabled() {
                    if let Some(ref params) = self.memory.backend_params {
                        let storage = crate::session::memory::MemoryStorage::new(
                            std::path::Path::new(&self.session_info.cwd),
                            None,
                        );
                        if let Err(e) = storage.ensure_initialized() {
                            tracing::warn!(error = %e, "failed to initialize memory storage on re-enable");
                            format!("Memory could not be enabled: {e}")
                        } else {
                            let backend =
                                crate::session::memory::MemoryBackendImpl::from_session_params(
                                    storage.clone(),
                                    params,
                                );
                            *self.memory.search_counter.borrow_mut() =
                                Some(backend.search_counter.clone());
                            let backend: std::sync::Arc<
                                dyn xai_grok_tools::types::memory_backend::MemoryBackend,
                            > = std::sync::Arc::new(backend);
                            let bridge = self.agent.borrow().tool_bridge().clone();
                            bridge.update_resource(backend.clone()).await;
                            if let Err(e) = self.register_memory_tools(&bridge).await {
                                tracing::warn!(error = %e, "memory tool registration failed during toggle");
                            }
                            *self.memory.storage.borrow_mut() = Some(storage);
                            "Memory enabled for this session.".to_owned()
                        }
                    } else {
                        "Memory cannot be enabled (not configured for this session).".to_owned()
                    }
                } else if !enabled && self.memory.is_enabled() {
                    let bridge = self.agent.borrow().tool_bridge().clone();
                    if !bridge.unregister_tool_by_name(
                        xai_grok_tools::implementations::memory::MEMORY_SEARCH_TOOL_NAME,
                    ) {
                        tracing::debug!("memory_search tool was not registered during unregister");
                    }
                    if !bridge.unregister_tool_by_name(
                        xai_grok_tools::implementations::memory::MEMORY_GET_TOOL_NAME,
                    ) {
                        tracing::debug!("memory_get tool was not registered during unregister");
                    }
                    *self.memory.storage.borrow_mut() = None;
                    *self.memory.search_counter.borrow_mut() = None;
                    "Memory disabled for this session.".to_owned()
                } else {
                    let state = if enabled { "enabled" } else { "disabled" };
                    format!("Memory is already {state}.")
                };
                self.send_host_turn_slash_command_output(&msg).await;
                self.refresh_goal_harness_enabled().await;
                ok_end_turn(0, None)
            }
            // GoalSet is handled directly in handle_prompt (before this
            // function is called) so the turn flows through to model inference
            // instead of ending immediately.
            BuiltinAction::GoalSet { .. } => {
                unreachable!("GoalSet is intercepted in handle_prompt")
            }
            BuiltinAction::DeepResearch { query } => {
                if query.is_empty() {
                    self.send_host_turn_slash_command_output(
                        "Usage: /deep-research <query>\nResearch with bounded parallel agents, \
                         independently cross-check the evidence, and write a concise cited report.",
                    )
                    .await;
                    return ok_end_turn(0, None);
                }
                let resolved = match crate::session::workflow::registry::resolve_by_name(
                    "deep-research",
                    None,
                ) {
                    Ok(r) => r,
                    Err(e) => {
                        self.send_host_turn_slash_command_output(&format!(
                            "deep-research workflow unavailable: {e}"
                        ))
                        .await;
                        return ok_end_turn(0, None);
                    }
                };
                let spec = crate::session::workflow::manager::LaunchSpec {
                    objective: query.clone(),
                    args: serde_json::json!({ "query": query }),
                    agent_budget: None,
                    resume_run_id: None,
                };
                let launched = self.workflow_manager.lock().await.launch(resolved, spec);
                match launched {
                    Ok((run_id, outcome_rx)) => {
                        let (display, objective) = self
                            .workflow_tracker()
                            .await
                            .lock()
                            .get(&run_id)
                            .map(|r| (r.name.clone(), r.objective.clone()))
                            .unwrap_or_else(|| ("deep-research".to_string(), String::new()));
                        self.push_workflow_launch_reminder(
                            &display,
                            &run_id,
                            &objective,
                            &format!("/deep-research {objective}"),
                            false,
                        );
                        self.send_host_turn_slash_command_output(&format!(
                            "Deep research '{display}' started in the background. It will \
                             cross-check candidate claims and return a concise cited report here. \
                             Use /workflows to follow progress."
                        ))
                        .await;
                        tokio::spawn(async move {
                            if let Ok(outcome) = outcome_rx.await {
                                tracing::info!(run_id, ?outcome, "deep-research finished");
                            }
                        });
                    }
                    Err(e) => {
                        self.send_host_turn_slash_command_output(&format!(
                            "Could not start deep research: {e}"
                        ))
                        .await;
                    }
                }
                ok_end_turn(0, None)
            }
            BuiltinAction::WorkflowManage { run_id, op } => {
                let msg = self.manage_workflow_run(&run_id, &op).await;
                self.send_host_turn_slash_command_output(&msg).await;
                ok_end_turn(0, None)
            }
            BuiltinAction::WorkflowLaunch { name, input } => {
                let (registry, _) = self.named_workflow_snapshot();
                let msg = self.launch_named_workflow(&registry, &name, &input).await;
                self.send_host_turn_slash_command_output(&msg).await;
                ok_end_turn(0, None)
            }
            BuiltinAction::GoalStatus => {
                let current_tokens = self.chat_state_handle.get_total_tokens().await as i64;
                let goal_tokens = self.goal_tokens_used(current_tokens);
                let msg = {
                    let mut tracker = self.goal_tracker.lock();
                    tracker.account_elapsed();
                    match tracker.snapshot() {
                        Some(goal) => format!(
                            "Goal: {}\nStatus: {:?} | Phase: {:?}\nGoal tokens used: {}\nElapsed: {}",
                            goal.objective,
                            goal.status,
                            goal.phase,
                            goal_tokens,
                            crate::session::goal_orchestrator::format_elapsed(goal.elapsed_ms),
                        ),
                        None => "No goal is currently set. Use /goal <objective> to start one."
                            .to_string(),
                    }
                };
                self.send_host_turn_slash_command_output(&msg).await;
                ok_end_turn(0, None)
            }
            BuiltinAction::GoalPause => {
                let current_tokens = self.chat_state_handle.get_total_tokens().await as i64;
                use crate::session::goal_tracker::{GoalPauseReason, GoalStatus};
                let (msg, changed) = {
                    let mut tracker = self.goal_tracker.lock();
                    match tracker.status() {
                        Some(GoalStatus::Active) => {
                            tracker.pause(GoalPauseReason::User);
                            ("Goal paused. Use /goal resume to continue.", true)
                        }
                        Some(status) if status.is_paused() => ("Goal is already paused.", false),
                        Some(GoalStatus::Complete) => ("Goal is already complete.", false),
                        Some(GoalStatus::BudgetLimited) => ("Goal is budget-limited.", false),
                        None => ("No goal is currently set.", false),
                        Some(_) => ("Goal is not active.", false),
                    }
                };
                if changed {
                    self.clear_pending_classifier_completions();
                    let (tokens_used, finished) = self.goal_tokens(current_tokens);
                    self.goal_notify_sender().emit_goal_updated(
                        &mut self.goal_tracker.lock(),
                        tokens_used,
                        finished,
                    );
                }
                self.send_host_turn_slash_command_output(msg).await;
                ok_end_turn(0, None)
            }
            // GoalResume is intercepted in handle_prompt (like GoalSet) so a
            // successful resume flows through to inference — see `resume_goal`.
            BuiltinAction::GoalResume => {
                unreachable!("GoalResume is intercepted in handle_prompt")
            }
            BuiltinAction::GoalClear => {
                let (respond_to, deleted) = tokio::sync::oneshot::channel();
                if self
                    .notifications
                    .persistence_tx
                    .send(PersistenceMsg::DeleteGoalModeState { respond_to })
                    .is_err()
                    || !matches!(deleted.await, Ok(Ok(())))
                {
                    self.send_host_turn_slash_command_output(
                        "Could not durably clear the goal. The goal remains loaded; retry /goal clear.",
                    )
                    .await;
                    return ok_end_turn(0, None);
                }
                self.goal_tracker.lock().clear();
                self.goal_continuation_streak
                    .store(0, std::sync::atomic::Ordering::Relaxed);
                self.goal_blocked_streak
                    .store(0, std::sync::atomic::Ordering::Relaxed);
                self.goal_turn_task_ids.lock().clear();
                self.subagent_token_records.lock().clear();
                self.clear_pending_classifier_completions();
                self.send_xai_notification(crate::session::goal_orchestrator::build_goal_cleared())
                    .await;
                self.send_host_turn_slash_command_output("Goal cleared.")
                    .await;
                ok_end_turn(0, None)
            }
            BuiltinAction::ConnectBrowse => {
                let text = match crate::accounts::AccountManager::load() {
                    Ok(manager) => format_connect_list(&manager),
                    Err(e) => format!("Failed to load accounts: {e}"),
                };
                self.send_host_turn_slash_command_output(&text).await;
                ok_end_turn(0, None)
            }
            BuiltinAction::ConnectAdd {
                name,
                provider,
                api_key,
                base_url,
                models,
            } => {
                if name.is_empty() || provider.is_empty() || api_key.is_empty() {
                    self.send_host_turn_slash_command_output(
                        "Usage: /connect add <name> <provider> <key> [base-url] [model-a,model-b]\n\n\
                         Providers: opencode_zen, opencode_go, openai, anthropic, ollama\n\
                         With no model list, Bandicot validates the credentials and discovers models before saving.\n\
                         For a provider without `/models`, supply an explicit comma-separated model list.",
                    )
                    .await;
                    return ok_end_turn(0, None);
                }
                let provider_type = crate::accounts::storage::ProviderId::parse(&provider);
                let duplicate = match crate::accounts::AccountManager::load() {
                    Ok(manager) => manager
                        .accounts()
                        .iter()
                        .any(|account| account.name.eq_ignore_ascii_case(&name)),
                    Err(error) => {
                        self.send_host_turn_slash_command_output(&format!(
                            "Error loading accounts; account was not saved: {error}"
                        ))
                        .await;
                        return ok_end_turn(0, None);
                    }
                };
                if duplicate {
                    self.send_host_turn_slash_command_output(&format!(
                        "Error: account '{name}' already exists"
                    ))
                    .await;
                    return ok_end_turn(0, None);
                }
                let candidate = crate::accounts::storage::new_account_entry(
                    name,
                    provider_type,
                    api_key,
                    base_url,
                    models,
                );
                let result = match prepare_connect_account(candidate).await {
                    Ok(account) => crate::accounts::storage::insert_account(account),
                    Err(error) => Err(error.context("account was not saved")),
                };
                match result {
                    Ok(entry) => {
                        let msg = format_connect_model_result("Account added", &entry);
                        self.send_host_turn_slash_command_output(&msg).await;
                    }
                    Err(e) => {
                        self.send_host_turn_slash_command_output(&format!("Error: {e}"))
                            .await;
                    }
                }
                ok_end_turn(0, None)
            }
            BuiltinAction::ConnectRemove { name } => {
                if name.is_empty() {
                    self.send_host_turn_slash_command_output("Usage: /connect remove <name>")
                        .await;
                    return ok_end_turn(0, None);
                }
                match crate::accounts::storage::remove_account_with_stats(&name) {
                    Ok(removed) => {
                        let msg = format!(
                            "Account '{}' removed. {} fallback route(s) pruned.",
                            removed.account.name, removed.fallback_routes_pruned
                        );
                        self.send_host_turn_slash_command_output(&msg).await;
                    }
                    Err(e) => {
                        self.send_host_turn_slash_command_output(&format!("Error: {e}"))
                            .await;
                    }
                }
                ok_end_turn(0, None)
            }
            BuiltinAction::ConnectList => {
                let text = match crate::accounts::AccountManager::load() {
                    Ok(manager) => format_connect_list(&manager),
                    Err(e) => format!("Failed to load accounts: {e}"),
                };
                self.send_host_turn_slash_command_output(&text).await;
                ok_end_turn(0, None)
            }
            BuiltinAction::ConnectEnable { name } => {
                if name.is_empty() {
                    self.send_host_turn_slash_command_output("Usage: /connect enable <name>")
                        .await;
                    return ok_end_turn(0, None);
                }
                match crate::accounts::AccountManager::load().and_then(|mut m| m.enable(&name)) {
                    Ok(entry) => {
                        let msg = format_connect_model_result("Account enabled", &entry);
                        self.send_host_turn_slash_command_output(&msg).await;
                    }
                    Err(e) => {
                        self.send_host_turn_slash_command_output(&format!("Error: {e}"))
                            .await;
                    }
                }
                ok_end_turn(0, None)
            }
            BuiltinAction::ConnectDisable { name } => {
                if name.is_empty() {
                    self.send_host_turn_slash_command_output("Usage: /connect disable <name>")
                        .await;
                    return ok_end_turn(0, None);
                }
                match crate::accounts::AccountManager::load().and_then(|mut m| m.disable(&name)) {
                    Ok(entry) => {
                        let msg = format_connect_model_result("Account disabled", &entry);
                        self.send_host_turn_slash_command_output(&msg).await;
                    }
                    Err(e) => {
                        self.send_host_turn_slash_command_output(&format!("Error: {e}"))
                            .await;
                    }
                }
                ok_end_turn(0, None)
            }
            BuiltinAction::ConnectOrder { name, position } => {
                if name.is_empty() {
                    self.send_host_turn_slash_command_output(
                        "Usage: /connect order <name> <position>",
                    )
                    .await;
                    return ok_end_turn(0, None);
                }
                match crate::accounts::AccountManager::load()
                    .and_then(|mut m| m.reorder(&name, position))
                {
                    Ok(()) => {
                        let msg = format!("Account '{}' moved to position {}", name, position);
                        self.send_host_turn_slash_command_output(&msg).await;
                    }
                    Err(e) => {
                        self.send_host_turn_slash_command_output(&format!("Error: {e}"))
                            .await;
                    }
                }
                ok_end_turn(0, None)
            }
            BuiltinAction::ConnectStatus => {
                let text = match crate::accounts::AccountManager::load() {
                    Ok(manager) => {
                        let mut lines = vec!["Account status:".to_string(), String::new()];
                        if manager.has_accounts() {
                            for (index, account) in manager.accounts().iter().enumerate() {
                                lines.push(format_connect_account_line(account, Some(index)));
                            }
                        } else {
                            lines.push("  No accounts configured.".to_owned());
                        }
                        lines.push(String::new());
                        lines.push(format!(
                            "Total: {} accounts, {} enabled",
                            manager.total_count(),
                            manager.enabled_count(),
                        ));
                        lines.push(format!("Build: Bandicot {}", xai_grok_version::VERSION));
                        lines.push(format!(
                            "Source: {}",
                            option_env!("GIT_COMMIT")
                                .unwrap_or(include_str!("../../../../../../SOURCE_REV"))
                                .trim()
                        ));
                        lines.push(format!(
                            "Executable: {}",
                            std::env::current_exe()
                                .map(|path| path.display().to_string())
                                .unwrap_or_else(|_| "unknown".to_string())
                        ));
                        lines.push(format!(
                            "Store: {}",
                            crate::accounts::storage::accounts_path().display()
                        ));
                        lines.join("\n")
                    }
                    Err(e) => format!("Failed to load accounts: {e}"),
                };
                self.send_host_turn_slash_command_output(&text).await;
                ok_end_turn(0, None)
            }
            BuiltinAction::ConnectRefreshModels { name } => {
                let account = crate::accounts::AccountManager::load().and_then(|manager| {
                    manager
                        .get_account(&name)
                        .cloned()
                        .ok_or_else(|| anyhow::anyhow!("account '{name}' not found"))
                });
                let text = match account {
                    Ok(account) => {
                        match crate::accounts::providers::discover_models(&account).await {
                            Ok(models) => {
                                match crate::accounts::AccountManager::load().and_then(
                                    |mut manager| {
                                        manager.update_models(&account.id, Some(models), None)
                                    },
                                ) {
                                    Ok(updated) => format_connect_model_result(
                                        "Model catalog refreshed",
                                        &updated,
                                    ),
                                    Err(error) => format!("Error saving model catalog: {error}"),
                                }
                            }
                            Err(error) => format!("Provider validation failed: {error}"),
                        }
                    }
                    Err(error) => format!("Error: {error}"),
                };
                self.send_host_turn_slash_command_output(&text).await;
                ok_end_turn(0, None)
            }
            BuiltinAction::ConnectSetModels { name, models } => {
                let result = crate::accounts::AccountManager::load().and_then(|mut manager| {
                    let account_id = manager
                        .get_account(&name)
                        .map(|account| account.id.clone())
                        .ok_or_else(|| anyhow::anyhow!("account '{name}' not found"))?;
                    manager.update_models(&account_id, None, Some(models.clone()))
                });
                let text = match result {
                    Ok(updated) => format_connect_model_result("Model routes updated", &updated),
                    Err(error) => format!("Error: {error}"),
                };
                self.send_host_turn_slash_command_output(&text).await;
                ok_end_turn(0, None)
            }
            BuiltinAction::ConnectFallback {
                operation,
                route_id,
            } => {
                let result = crate::accounts::AccountManager::load().and_then(|mut manager| {
                    let mut chain = manager.snapshot().fallback_chain;
                    match operation.as_str() {
                        "clear" => chain.clear(),
                        "add" => {
                            let route = manager
                                .all_model_routes()
                                .into_iter()
                                .find(|route| route.route_id == route_id)
                                .ok_or_else(|| {
                                    anyhow::anyhow!("model route '{route_id}' not found")
                                })?;
                            if !chain.iter().any(|item| item.route_id() == route.route_id) {
                                chain.push(crate::accounts::storage::FallbackRoute {
                                    account_id: route.account_id,
                                    model_id: route.model_id,
                                    enabled: true,
                                });
                            }
                        }
                        "remove" => chain.retain(|item| item.route_id() != route_id),
                        "up" | "down" => {
                            let index = chain
                                .iter()
                                .position(|item| item.route_id() == route_id)
                                .ok_or_else(|| {
                                anyhow::anyhow!("fallback route '{route_id}' not found")
                            })?;
                            let target = if operation == "up" {
                                index.saturating_sub(1)
                            } else {
                                (index + 1).min(chain.len().saturating_sub(1))
                            };
                            chain.swap(index, target);
                        }
                        _ => anyhow::bail!(
                            "Usage: /connect fallback <add|remove|up|down|clear> [route-id]"
                        ),
                    }
                    manager.set_fallback_chain(chain)
                });
                let text = match result {
                    Ok(()) => crate::accounts::AccountManager::load()
                        .map(|manager| format_connect_list(&manager))
                        .unwrap_or_else(|error| {
                            format!("Fallback updated, but reload failed: {error}")
                        }),
                    Err(error) => format!("Error: {error}"),
                };
                self.send_host_turn_slash_command_output(&text).await;
                ok_end_turn(0, None)
            }
            BuiltinAction::ModelsBrowse => {
                let text = match crate::accounts::AccountManager::load() {
                    Ok(manager) => manager.format_model_routes(),
                    Err(error) => format!("Failed to load model routes: {error}"),
                };
                self.send_slash_command_output(&text).await;
                ok_end_turn(0, None)
            }
            BuiltinAction::ModelsSelect { route_id } => {
                let selected = crate::accounts::AccountManager::load().and_then(|manager| {
                    manager
                        .all_model_routes()
                        .into_iter()
                        .find(|route| route.route_id == route_id)
                        .ok_or_else(|| anyhow::anyhow!("model route '{route_id}' was not found"))
                });
                match selected {
                    Ok(route) => {
                        if let Some(mut config) = self.chat_state_handle.get_sampling_config().await
                        {
                            let service_tier_request = config.effective_service_tier.requested;
                            let service_tier_source = config.effective_service_tier.source;
                            let models = self.models_manager.models();
                            if let Some(entry) =
                                crate::accounts::catalog_entry_for_route(&route, &models)
                            {
                                config.max_completion_tokens = entry.max_completion_tokens;
                                config.temperature = entry.temperature;
                                config.top_p = entry.top_p;
                                config.api_backend = entry.api_backend.clone();
                                config.extra_headers = entry.extra_headers.clone();
                                config.context_window = entry.context_window;
                                config.reasoning_effort = entry.reasoning_effort;
                                config.stream_tool_calls = entry.stream_tool_calls;
                            } else if let Some(context_window) =
                                route.context_window.and_then(std::num::NonZeroU64::new)
                            {
                                config.context_window = context_window;
                            }
                            config.base_url.clone_from(&route.base_url);
                            config.model.clone_from(&route.model_id);
                            if route.provider.as_str()
                                == crate::accounts::storage::ProviderId::ANTHROPIC
                            {
                                config.api_backend = xai_grok_sampling_types::ApiBackend::Messages;
                            }
                            let provider_facts =
                                crate::agent::config::resolve_model_auth_facts(&config.model);
                            config.effective_service_tier =
                                xai_grok_sampling_types::resolve_service_tier(
                                    service_tier_request,
                                    &provider_facts.capabilities.service_tiers,
                                    service_tier_source,
                                );
                            config.hosted_multi_agent = Default::default();
                            self.chat_state_handle.update_sampling_config(config);
                            let existing = self.chat_state_handle.get_credentials().await;
                            self.chat_state_handle.update_credentials(
                                xai_chat_state::Credentials {
                                    api_key: route.credential.clone(),
                                    auth_type: xai_chat_state::AuthType::ApiKey,
                                    alpha_test_key: None,
                                    client_version: existing.client_version,
                                },
                            );
                            self.invalidate_model_auth_memo();
                            self.prepare_sampler_for_turn().await;
                            let _ =
                                crate::accounts::AccountManager::load().and_then(|mut manager| {
                                    manager.update_preferences(&route.route_id, None, true)
                                });
                            self.send_slash_command_output(&format!(
                                "Session route changed to {}",
                                route.display_name()
                            ))
                            .await;
                        } else {
                            self.send_slash_command_output(
                                "This session has no sampling configuration.",
                            )
                            .await;
                        }
                    }
                    Err(error) => {
                        self.send_slash_command_output(&format!("Error: {error}"))
                            .await;
                    }
                }
                ok_end_turn(0, None)
            }
            BuiltinAction::ModelsFavorite { route_id, favorite } => {
                let result = crate::accounts::AccountManager::load().and_then(|mut manager| {
                    if !manager
                        .all_model_routes()
                        .iter()
                        .any(|route| route.route_id == route_id)
                    {
                        anyhow::bail!("model route '{route_id}' was not found");
                    }
                    manager.update_preferences(&route_id, Some(favorite), false)
                });
                let text = match result {
                    Ok(_) if favorite => format!("Added '{route_id}' to favorites."),
                    Ok(_) => format!("Removed '{route_id}' from favorites."),
                    Err(error) => format!("Error: {error}"),
                };
                self.send_slash_command_output(&text).await;
                ok_end_turn(0, None)
            }
        }
    }

    async fn execute_fast_command(
        self: &Arc<Self>,
        command: crate::control_plane::agent_graph::FastCommand,
    ) -> String {
        use crate::control_plane::agent_graph::FastCommand;
        use xai_grok_sampling_types::{
            ServiceTierPreference, ServiceTierSource, resolve_service_tier,
        };

        let Some(mut cfg) = self.chat_state_handle.get_sampling_config().await else {
            return "Fast service tier: unavailable (no sampling config for this session)."
                .to_string();
        };
        let provider_facts = crate::agent::config::resolve_model_auth_facts(&cfg.model);

        match command {
            FastCommand::On => {
                let resolved = resolve_service_tier(
                    ServiceTierPreference::Fast,
                    &provider_facts.capabilities.service_tiers,
                    ServiceTierSource::Session,
                );
                cfg.effective_service_tier = resolved.clone();
                self.chat_state_handle.update_sampling_config(cfg);
                let _ = self.notifications.persistence_tx.send(
                    crate::session::persistence::PersistenceMsg::FastServiceTier(Some(
                        ServiceTierPreference::Fast,
                    )),
                );
                if resolved.supported {
                    "Fast service tier enabled for this session. OpenAI Responses requests will send service_tier=priority when the selected provider advertises priority support.".to_string()
                } else {
                    format!(
                        "Fast service tier requested, but the selected provider/model does not advertise priority support. No priority field will be sent. Reason: {}",
                        resolved.reason.unwrap_or_else(|| "unsupported".to_string())
                    )
                }
            }
            FastCommand::Off => {
                cfg.effective_service_tier = resolve_service_tier(
                    ServiceTierPreference::Standard,
                    &provider_facts.capabilities.service_tiers,
                    ServiceTierSource::Session,
                );
                self.chat_state_handle.update_sampling_config(cfg);
                let _ = self.notifications.persistence_tx.send(
                    crate::session::persistence::PersistenceMsg::FastServiceTier(Some(
                        ServiceTierPreference::Standard,
                    )),
                );
                "Fast service tier disabled for this session. Requests use the standard service tier.".to_string()
            }
            FastCommand::Status => format_fast_status(&cfg.effective_service_tier),
            FastCommand::Help => "Usage: /fast [on|off|status]".to_string(),
        }
    }

    async fn execute_ultra_command(self: &Arc<Self>, args: &str) -> String {
        use crate::control_plane::agent_graph::{
            UltraCommand, UltraOrchestrationConfig, format_ultra_status, parse_ultra_command,
        };

        if self.startup_hints.is_subagent {
            let mut state = self.ultra_orchestration.lock();
            *state = UltraOrchestrationConfig::default();
            return format_ultra_status(&state, true);
        }

        match parse_ultra_command(args) {
            UltraCommand::On { max_children } => {
                let config = {
                    let mut state = self.ultra_orchestration.lock();
                    let same_effective_policy = state.enabled
                        && state.max_children
                            == crate::control_plane::agent_graph::clamp_ultra_children(
                                max_children,
                            );
                    let config = UltraOrchestrationConfig {
                        enabled: true,
                        max_children,
                        policy_injected: same_effective_policy && state.policy_injected,
                        setting_source:
                            crate::control_plane::agent_graph::UltraSettingSource::Session,
                    }
                    .normalized();
                    *state = config;
                    config
                };
                let _ = self
                    .notifications
                    .persistence_tx
                    .send(crate::session::persistence::PersistenceMsg::UltraOrchestration(config));
                format!(
                    "Ultra orchestration enabled for this root session.\nMax child agents: {}",
                    config.max_children
                )
            }
            UltraCommand::Off => {
                // Mark the standard-mode policy pending. The next user turn
                // receives one explicit non-proactive block so a previously
                // injected Ultra instruction cannot remain effective. This
                // changes no child lifecycle state, so active children keep
                // running.
                let config = {
                    let mut state = self.ultra_orchestration.lock();
                    let config = UltraOrchestrationConfig {
                        enabled: false,
                        max_children: crate::control_plane::agent_graph::ULTRA_MAX_CHILDREN,
                        policy_injected: !state.enabled && state.policy_injected,
                        setting_source:
                            crate::control_plane::agent_graph::UltraSettingSource::Session,
                    };
                    *state = config;
                    config
                };
                let _ = self
                    .notifications
                    .persistence_tx
                    .send(crate::session::persistence::PersistenceMsg::UltraOrchestration(config));
                "Ultra orchestration disabled for this session.".to_string()
            }
            UltraCommand::Status => {
                let state = *self.ultra_orchestration.lock();
                let (active_children, pending_children) = self.ultra_child_counts.snapshot();
                let fast_state = self
                    .chat_state_handle
                    .get_sampling_config()
                    .await
                    .map(|cfg| format_fast_status(&cfg.effective_service_tier))
                    .unwrap_or_else(|| "Fast service tier: unavailable".to_string());
                let graph_state = crate::control_plane::agent_graph::AgentGraphControlPlane::new(
                    std::path::Path::new(&self.session_info.cwd),
                    Some(self.session_info.id.0.as_ref()),
                )
                .status("Active graph run");
                let usage = if args.trim().is_empty() {
                    "\nUsage: /ultra [on [--max-children <1-6>]|off|status]"
                } else {
                    ""
                };
                format!(
                    "{}\nActive children: {active_children}\nPending children: {pending_children}\n{fast_state}\n{graph_state}{usage}",
                    format_ultra_status(&state, false),
                )
            }
            UltraCommand::Help => {
                "Usage: /ultra [on [--max-children <1-6>]|off|status]".to_string()
            }
        }
    }

    async fn execute_feedback_command(self: &Arc<Self>, text: String) -> PromptTurnResult {
        if text.is_empty() {
            self.send_host_turn_slash_command_output("Usage: /feedback <text>")
                .await;
            return ok_end_turn(0, None);
        }

        let (sampling_config, model_metadata, credentials) = tokio::join!(
            self.chat_state_handle.get_sampling_config(),
            self.chat_state_handle.get_last_model_metadata(),
            self.chat_state_handle.get_credentials(),
        );
        let model_id = sampling_config.map(|c| c.model);
        let resolved_model_id = model_metadata.resolved_model_id;
        let client_version = credentials.client_version;

        use crate::session::feedback_manager::{SessionFeedbackData, SubmitOutcome};
        let outcome = self
            .feedback_manager
            .submit_text_feedback(
                text,
                SessionFeedbackData {
                    model_id,
                    resolved_model_id,
                    client_version,
                    session_cwd: self.session_info.cwd.clone(),
                },
                Some(&self.notifications.persistence_tx),
                self.telemetry_enabled,
            )
            .await;

        match outcome {
            SubmitOutcome::Submitted => {
                self.send_host_turn_slash_command_output("Feedback submitted. Thank you!")
                    .await;
            }
            SubmitOutcome::LocalOnly => {
                self.send_host_turn_slash_command_output(
                    "Feedback saved locally; no feedback server is configured for this session.",
                )
                .await;
            }
            SubmitOutcome::Failed(err) => {
                tracing::warn!(error = %err, "feedback submission failed");
                self.send_host_turn_slash_command_output(
                    "Feedback saved locally; submitting to the server failed (see logs).",
                )
                .await;
            }
        }

        ok_end_turn(0, None)
    }
}

pub(crate) fn format_fast_status(
    resolved: &xai_grok_sampling_types::ResolvedServiceTier,
) -> String {
    let wire = resolved.responses_wire_value().unwrap_or("<standard>");
    let support = if resolved.supported {
        "supported"
    } else {
        "unsupported"
    };
    let reason = resolved
        .reason
        .as_ref()
        .map(|reason| format!("\nReason: {reason}"))
        .unwrap_or_default();
    format!(
        "Fast service tier status:\nRequested: {:?}\nEffective wire value: {wire}\nSupport: {support}\nSource: {:?}{reason}",
        resolved.requested, resolved.source
    )
}

#[cfg(test)]
mod connect_tests {
    use super::*;

    fn account(models: Vec<&str>) -> crate::accounts::storage::AccountEntry {
        crate::accounts::storage::new_account_entry(
            "custom-a".into(),
            crate::accounts::storage::ProviderId::parse("custom"),
            "private-value".into(),
            Some("https://example.test/v1".into()),
            models.into_iter().map(str::to_owned).collect(),
        )
    }

    #[test]
    fn enabled_zero_route_account_is_an_explicit_warning() {
        let line = format_connect_account_line(&account(vec![]), None);
        assert!(line.contains("0 discovered, 0 usable route(s)"));
        assert!(line.contains("WARNING: enabled but has 0 usable routes"));
    }

    #[tokio::test]
    async fn explicit_models_skip_remote_discovery() {
        let prepared = prepare_connect_account(account(vec!["model-a", "model-b"]))
            .await
            .unwrap();
        assert_eq!(prepared.discovered_models.len(), 0);
        assert_eq!(prepared.usable_model_count(), 2);
        let output = format_connect_model_result("Account added", &prepared);
        assert!(!output.contains("private-value"));
    }

    #[tokio::test]
    async fn empty_remote_catalog_rejects_new_account() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0_u8; 2048];
            let _ = stream.read(&mut request).await.unwrap();
            let body = r#"{"data":[]}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(response.as_bytes()).await.unwrap();
        });
        let candidate = crate::accounts::storage::new_account_entry(
            "custom-a".into(),
            crate::accounts::storage::ProviderId::parse("custom"),
            "private-value".into(),
            Some(format!("http://{address}/v1")),
            vec![],
        );

        let error = prepare_connect_account(candidate).await.unwrap_err();
        server.await.unwrap();
        assert!(error.to_string().contains("returned 0 models"));
        assert!(error.to_string().contains("refusing to create"));
    }
}
