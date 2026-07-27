//! Account, provider-route, model-preference, and fallback management.

pub mod providers;
pub mod storage;

use anyhow::Result;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};
use storage::{
    AccountEntry, AccountsFile, FallbackRoute, ModelPreferences, ProviderId, add_account,
    disable_account, edit_account, enable_account, load_accounts, remove_account,
    remove_account_by_id, reorder_account, replace_fallback_chain, update_account_models,
    update_model_preferences,
};

/// Secret-free account data returned to ACP clients and rendered by the pager.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct AccountSummary {
    pub id: String,
    pub name: String,
    pub provider_id: String,
    pub provider_name: String,
    pub enabled: bool,
    pub auth_type: String,
    pub base_url: Option<String>,
    pub model_ids: Vec<String>,
    pub discovered_models: Vec<storage::DiscoveredModel>,
    pub models_refreshed_at: Option<String>,
}

impl From<&AccountEntry> for AccountSummary {
    fn from(value: &AccountEntry) -> Self {
        let auth_type = match value.auth {
            storage::AccountAuth::ApiKey { .. } => "api_key",
            storage::AccountAuth::ExternalProxy { .. } => "external_proxy",
            storage::AccountAuth::None => "none",
        };
        Self {
            id: value.id.clone(),
            name: value.name.clone(),
            provider_id: value.provider.as_str().to_owned(),
            provider_name: value.provider.display_name().to_owned(),
            enabled: value.enabled,
            auth_type: auth_type.to_owned(),
            base_url: value.base_url.clone(),
            model_ids: value.model_allowlist.clone(),
            discovered_models: value.discovered_models.clone(),
            models_refreshed_at: value.models_refreshed_at.clone(),
        }
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct ProviderSummary {
    pub id: String,
    pub name: String,
    pub default_base_url: Option<String>,
    pub authentication_types: Vec<String>,
}

fn provider_summaries(accounts: &[AccountEntry]) -> Vec<ProviderSummary> {
    let mut providers = vec![
        ProviderId::parse("zen"),
        ProviderId::parse("go"),
        ProviderId::parse("openai"),
        ProviderId::parse("anthropic"),
        ProviderId::parse("codex"),
        ProviderId::parse("ollama"),
    ];
    providers.extend(accounts.iter().map(|account| account.provider.clone()));
    providers.sort();
    providers.dedup();
    providers
        .into_iter()
        .map(|provider| {
            let keyless = matches!(provider.as_str(), ProviderId::OLLAMA | ProviderId::APPLE);
            ProviderSummary {
                id: provider.as_str().to_owned(),
                name: provider.display_name().to_owned(),
                default_base_url: provider.default_base_url().map(str::to_owned),
                authentication_types: if keyless {
                    vec!["none".to_owned()]
                } else if provider.as_str() == ProviderId::OPENAI_CODEX_PLAN {
                    vec!["external_proxy".to_owned()]
                } else {
                    vec!["api_key".to_owned()]
                },
            }
        })
        .collect()
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct AccountSnapshot {
    pub version: u32,
    pub generation: u64,
    pub accounts: Vec<AccountSummary>,
    pub providers: Vec<ProviderSummary>,
    pub fallback_chain: Vec<FallbackRoute>,
    pub model_preferences: ModelPreferences,
    pub route_health: Vec<RouteHealth>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct RouteHealth {
    pub route_id: String,
    pub state: String,
    pub reason: String,
    pub retry_after_secs: u64,
}

#[derive(Debug, Clone)]
struct RouteCooldown {
    reason: String,
    until: Instant,
}

#[derive(Debug, Clone)]
struct StickyRoute {
    route_id: String,
    until: Instant,
}

static ROUTE_COOLDOWNS: LazyLock<Mutex<HashMap<String, RouteCooldown>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static ACCOUNT_COOLDOWNS: LazyLock<Mutex<HashMap<String, RouteCooldown>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static STICKY_ROUTES: LazyLock<Mutex<HashMap<String, StickyRoute>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// A successful fallback remains preferred for this long. The state is
/// process-local and secret-free; restarting Bandicot always returns to the
/// configured primary route.
const STICKY_ROUTE_TTL: Duration = Duration::from_secs(5 * 60);
const SYNTHETIC_PRIMARY_PREFIX: &str = "session-primary::";

fn account_id_from_route_id(route_id: &str) -> Option<&str> {
    if route_id.starts_with(SYNTHETIC_PRIMARY_PREFIX) {
        return None;
    }
    route_id.split_once("::").map(|(account_id, _)| account_id)
}

pub fn mark_route_cooldown(route_id: &str, reason: &str, retry_after_secs: Option<u64>) {
    mark_route_cooldown_at(route_id, reason, retry_after_secs, Instant::now());
}

fn mark_route_cooldown_at(
    route_id: &str,
    reason: &str,
    retry_after_secs: Option<u64>,
    now: Instant,
) {
    let is_quota_exhausted = reason == "quota_exhausted";
    let fallback = if is_quota_exhausted { 900 } else { 60 };
    let duration = retry_after_secs
        .unwrap_or(fallback)
        .max(if is_quota_exhausted { fallback } else { 1 });
    let cooldown = RouteCooldown {
        reason: reason.to_owned(),
        until: now + Duration::from_secs(duration),
    };
    let mut cooldowns = ROUTE_COOLDOWNS.lock().unwrap();
    let mut account_cooldowns = ACCOUNT_COOLDOWNS.lock().unwrap();
    cooldowns.insert(route_id.to_owned(), cooldown.clone());
    if is_quota_exhausted && let Some(account_id) = account_id_from_route_id(route_id) {
        account_cooldowns.insert(account_id.to_owned(), cooldown);
    }
    drop(account_cooldowns);
    drop(cooldowns);

    let failed_account_id = is_quota_exhausted
        .then(|| account_id_from_route_id(route_id))
        .flatten();
    STICKY_ROUTES.lock().unwrap().retain(|_, sticky| {
        sticky.route_id != route_id
            && !failed_account_id.is_some_and(|account_id| {
                account_id_from_route_id(&sticky.route_id) == Some(account_id)
            })
    });
}

pub fn route_is_available(route_id: &str) -> bool {
    route_is_available_at(route_id, Instant::now())
}

fn route_is_available_at(route_id: &str, now: Instant) -> bool {
    let mut health = ROUTE_COOLDOWNS.lock().unwrap();
    let mut account_health = ACCOUNT_COOLDOWNS.lock().unwrap();
    health.retain(|_, cooldown| cooldown.until > now);
    account_health.retain(|_, cooldown| cooldown.until > now);
    !health.contains_key(route_id)
        && account_id_from_route_id(route_id)
            .is_none_or(|account_id| !account_health.contains_key(account_id))
}

/// Keep a working fallback sticky for subsequent model/tool loops.
///
/// The map stores only route IDs and expiration times. Credentials never enter
/// this state.
pub(crate) fn mark_route_success(primary_key: &str, route_id: &str) {
    mark_route_success_at(primary_key, route_id, Instant::now(), STICKY_ROUTE_TTL);
}

/// Build a stable process-local identity without retaining a URL, credential,
/// or model name in the sticky-state map.
pub(crate) fn secret_free_primary_key(base_url: &str, model_id: &str) -> String {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    base_url.trim_end_matches('/').hash(&mut hasher);
    model_id.hash(&mut hasher);
    format!("session-primary::{:016x}", hasher.finish())
}

fn mark_route_success_at(primary_key: &str, route_id: &str, now: Instant, ttl: Duration) {
    if ttl.is_zero() {
        STICKY_ROUTES.lock().unwrap().remove(primary_key);
        return;
    }
    // A late success from an already in-flight request must not erase an
    // account-wide hard-quota cooldown recorded by another request.
    ROUTE_COOLDOWNS.lock().unwrap().remove(route_id);
    STICKY_ROUTES.lock().unwrap().insert(
        primary_key.to_owned(),
        StickyRoute {
            route_id: route_id.to_owned(),
            until: now + ttl,
        },
    );
}

fn sticky_route_at(primary_key: &str, now: Instant) -> Option<String> {
    let mut stickies = STICKY_ROUTES.lock().unwrap();
    stickies.retain(|_, sticky| sticky.until > now);
    stickies
        .get(primary_key)
        .map(|sticky| sticky.route_id.clone())
}

fn route_health() -> Vec<RouteHealth> {
    let now = Instant::now();
    let mut cooldowns = ROUTE_COOLDOWNS.lock().unwrap();
    let mut account_cooldowns = ACCOUNT_COOLDOWNS.lock().unwrap();
    cooldowns.retain(|_, cooldown| cooldown.until > now);
    account_cooldowns.retain(|_, cooldown| cooldown.until > now);
    let mut health = cooldowns
        .iter()
        .map(|(route_id, cooldown)| RouteHealth {
            route_id: route_id.clone(),
            state: "cooldown".to_owned(),
            reason: cooldown.reason.clone(),
            retry_after_secs: cooldown.until.saturating_duration_since(now).as_secs(),
        })
        .collect::<Vec<_>>();
    health.extend(
        account_cooldowns
            .iter()
            .map(|(account_id, cooldown)| RouteHealth {
                route_id: format!("account::{account_id}"),
                state: "cooldown".to_owned(),
                reason: cooldown.reason.clone(),
                retry_after_secs: cooldown.until.saturating_duration_since(now).as_secs(),
            }),
    );
    drop(account_cooldowns);
    drop(cooldowns);
    health.sort_by(|left, right| left.route_id.cmp(&right.route_id));
    health
}

#[derive(Debug, Clone)]
pub struct ResolvedRoute {
    pub route_id: String,
    pub account_id: String,
    pub account_name: String,
    pub provider: ProviderId,
    pub model_id: String,
    pub base_url: String,
    pub credential: Option<String>,
    pub context_window: Option<u64>,
}

/// Runtime account routing shared by normal turns and compaction.
///
/// `start_with_primary` tells the caller whether to use its unchanged session
/// config first. `fallback_routes` contains only enabled, healthy, distinct
/// account routes in attempt order. `primary_key` is secret-free and may be
/// used to make a successful fallback sticky.
#[derive(Debug, Clone)]
pub(crate) struct RuntimeRoutePlan {
    pub(crate) primary: Option<ResolvedRoute>,
    pub(crate) primary_key: String,
    pub(crate) start_with_primary: bool,
    pub(crate) fallback_routes: Vec<ResolvedRoute>,
}

impl RuntimeRoutePlan {
    pub(crate) fn is_exhausted(&self) -> bool {
        !self.start_with_primary && self.fallback_routes.is_empty()
    }
}

impl ResolvedRoute {
    pub fn display_name(&self) -> String {
        format!(
            "{} / {} / {}",
            self.provider.display_name(),
            self.account_name,
            self.model_id
        )
    }
}

#[derive(Debug, Clone)]
pub struct AccountManager {
    file: AccountsFile,
}

impl AccountManager {
    pub fn load() -> Result<Self> {
        Ok(Self {
            file: load_accounts()?,
        })
    }
    pub fn accounts(&self) -> &[AccountEntry] {
        &self.file.accounts
    }
    pub fn enabled_accounts(&self) -> Vec<&AccountEntry> {
        self.file.accounts.iter().filter(|a| a.enabled).collect()
    }
    pub fn get_account(&self, name: &str) -> Option<&AccountEntry> {
        self.file.accounts.iter().find(|a| a.name == name)
    }
    pub fn get_account_by_id(&self, id: &str) -> Option<&AccountEntry> {
        self.file.accounts.iter().find(|account| account.id == id)
    }
    pub fn snapshot(&self) -> AccountSnapshot {
        AccountSnapshot {
            version: self.file.version,
            generation: self.file.generation,
            accounts: self
                .file
                .accounts
                .iter()
                .map(AccountSummary::from)
                .collect(),
            providers: provider_summaries(&self.file.accounts),
            fallback_chain: self.file.fallback_chain.clone(),
            model_preferences: self.file.model_preferences.clone(),
            route_health: route_health(),
        }
    }
    pub fn add(
        &mut self,
        name: String,
        provider: ProviderId,
        api_key: String,
        base_url: Option<String>,
        catalog: Option<String>,
    ) -> Result<AccountEntry> {
        let entry = add_account(name, provider, api_key, base_url, catalog)?;
        self.reload()?;
        Ok(entry)
    }
    pub fn remove(&mut self, name: &str) -> Result<AccountEntry> {
        let result = remove_account(name)?;
        self.reload()?;
        Ok(result)
    }
    pub fn remove_by_id(&mut self, id: &str) -> Result<AccountEntry> {
        let result = remove_account_by_id(id)?;
        self.reload()?;
        Ok(result)
    }
    pub fn edit(
        &mut self,
        id: &str,
        name: Option<String>,
        provider: Option<ProviderId>,
        auth: Option<storage::AccountAuth>,
        base_url: Option<Option<String>>,
        enabled: Option<bool>,
    ) -> Result<AccountEntry> {
        let result = edit_account(id, name, provider, auth, base_url, enabled)?;
        self.reload()?;
        Ok(result)
    }
    pub fn enable(&mut self, name: &str) -> Result<AccountEntry> {
        let result = enable_account(name)?;
        self.reload()?;
        Ok(result)
    }
    pub fn disable(&mut self, name: &str) -> Result<AccountEntry> {
        let result = disable_account(name)?;
        self.reload()?;
        Ok(result)
    }
    pub fn reorder(&mut self, name: &str, position: usize) -> Result<()> {
        reorder_account(name, position)?;
        self.reload()
    }
    pub fn set_fallback_chain(&mut self, chain: Vec<FallbackRoute>) -> Result<()> {
        replace_fallback_chain(chain)?;
        self.reload()
    }
    pub fn update_preferences(
        &mut self,
        route: &str,
        favorite: Option<bool>,
        recent: bool,
    ) -> Result<ModelPreferences> {
        let result = update_model_preferences(route, favorite, recent)?;
        self.reload()?;
        Ok(result)
    }
    pub fn update_models(
        &mut self,
        account_id: &str,
        discovered: Option<Vec<storage::DiscoveredModel>>,
        allowlist: Option<Vec<String>>,
    ) -> Result<AccountEntry> {
        let result = update_account_models(account_id, discovered, allowlist)?;
        self.reload()?;
        Ok(result)
    }
    pub fn enabled_count(&self) -> usize {
        self.enabled_accounts().len()
    }
    pub fn total_count(&self) -> usize {
        self.file.accounts.len()
    }
    pub fn has_accounts(&self) -> bool {
        !self.file.accounts.is_empty()
    }
    pub fn has_enabled_accounts(&self) -> bool {
        self.file.accounts.iter().any(|a| a.enabled)
    }

    pub fn fallback_routes(&self) -> Vec<ResolvedRoute> {
        self.file
            .fallback_chain
            .iter()
            .filter(|route| route.enabled)
            .filter_map(|route| {
                let account = self
                    .file
                    .accounts
                    .iter()
                    .find(|a| a.id == route.account_id && a.enabled)?;
                Some(resolve_route(account, &route.model_id))
            })
            .collect()
    }

    pub fn all_model_routes(&self) -> Vec<ResolvedRoute> {
        self.file
            .accounts
            .iter()
            .filter(|account| account.enabled)
            .flat_map(|account| {
                let models = if account.model_allowlist.is_empty() {
                    account
                        .discovered_models
                        .iter()
                        .map(|m| m.id.as_str())
                        .collect::<Vec<_>>()
                } else {
                    account
                        .model_allowlist
                        .iter()
                        .map(String::as_str)
                        .collect::<Vec<_>>()
                };
                models
                    .into_iter()
                    .map(|model| resolve_route(account, model))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    pub fn find_enabled_route(&self, base_url: &str, model_id: &str) -> Option<ResolvedRoute> {
        self.find_enabled_route_with_credential(base_url, model_id, None)
    }

    /// Identify a connected primary without relying on model discovery.
    ///
    /// An account whose allowlist and discovered-model list are both empty
    /// accepts the active session model. When a credential is available it is
    /// used only for this in-memory comparison; it is never included in the
    /// returned identity or sticky state.
    pub(crate) fn find_enabled_route_with_credential(
        &self,
        base_url: &str,
        model_id: &str,
        credential: Option<&str>,
    ) -> Option<ResolvedRoute> {
        let normalized_base_url = base_url.trim_end_matches('/');
        self.file
            .accounts
            .iter()
            .filter(|account| account.enabled)
            .filter(|account| {
                let account_base_url = account
                    .base_url
                    .as_deref()
                    .or_else(|| account.provider.default_base_url())
                    .unwrap_or_default()
                    .trim_end_matches('/');
                account_base_url == normalized_base_url
            })
            .filter(|account| {
                let accepts_any_model =
                    account.model_allowlist.is_empty() && account.discovered_models.is_empty();
                accepts_any_model
                    || account
                        .model_allowlist
                        .iter()
                        .any(|model| model == model_id)
                    || account
                        .discovered_models
                        .iter()
                        .any(|model| model.id == model_id)
            })
            .filter(|account| {
                credential.is_none_or(|value| account.auth.credential() == Some(value))
            })
            .map(|account| resolve_route(account, model_id))
            .next()
    }

    /// Build the ordered, reusable route plan for a session primary.
    pub(crate) fn runtime_route_plan(
        &self,
        base_url: &str,
        model_id: &str,
        credential: Option<&str>,
    ) -> RuntimeRoutePlan {
        self.runtime_route_plan_at(base_url, model_id, credential, Instant::now())
    }

    fn runtime_route_plan_at(
        &self,
        base_url: &str,
        model_id: &str,
        credential: Option<&str>,
        now: Instant,
    ) -> RuntimeRoutePlan {
        let primary = self.find_enabled_route_with_credential(base_url, model_id, credential);
        let primary_key = primary.as_ref().map_or_else(
            || secret_free_primary_key(base_url, model_id),
            |route| route.route_id.clone(),
        );
        let sticky_route_id = sticky_route_at(&primary_key, now);
        let primary_health_key = primary
            .as_ref()
            .map_or(primary_key.as_str(), |route| route.route_id.as_str());
        let primary_available = route_is_available_at(primary_health_key, now);

        let mut seen_routes: Vec<(String, String, Option<String>)> = Vec::new();
        let mut fallback_routes =
            self.fallback_routes()
                .into_iter()
                .filter(|route| {
                    let same_as_primary_config = route.base_url.trim_end_matches('/')
                        == base_url.trim_end_matches('/')
                        && route.model_id == model_id
                        && route.credential.as_deref() == credential;
                    let duplicates_primary = same_as_primary_config
                        || primary
                            .as_ref()
                            .is_some_and(|primary| route.route_id == primary.route_id);
                    let duplicates_fallback = seen_routes.iter().any(
                        |(seen_base_url, seen_model_id, seen_credential)| {
                            seen_base_url == route.base_url.trim_end_matches('/')
                                && seen_model_id == &route.model_id
                                && seen_credential == &route.credential
                        },
                    );
                    let include = !duplicates_primary
                        && !duplicates_fallback
                        && route_is_available_at(&route.route_id, now);
                    if include {
                        seen_routes.push((
                            route.base_url.trim_end_matches('/').to_owned(),
                            route.model_id.clone(),
                            route.credential.clone(),
                        ));
                    }
                    include
                })
                .collect::<Vec<_>>();

        let sticky_is_usable = sticky_route_id.as_deref().is_some_and(|route_id| {
            if let Some(index) = fallback_routes
                .iter()
                .position(|route| route.route_id == route_id)
            {
                let sticky = fallback_routes.remove(index);
                fallback_routes.insert(0, sticky);
                true
            } else {
                false
            }
        });

        RuntimeRoutePlan {
            primary,
            primary_key,
            start_with_primary: primary_available && !sticky_is_usable,
            fallback_routes,
        }
    }

    pub fn format_list(&self) -> String {
        if self.file.accounts.is_empty() {
            return concat!(
                "No accounts configured.\n\n",
                "Run `/connect add <name> <provider> <key> [base-url] [model-a,model-b]` or open `/connect` in the TUI.\n",
                "Without an explicit model list, Bandicot validates the account and discovers its models before saving."
            ).to_owned();
        }
        let mut lines = vec![format!(
            "Connected accounts ({}/{} enabled) · schema v{} · generation {}",
            self.enabled_count(),
            self.total_count(),
            self.file.version,
            self.file.generation
        )];
        for (index, account) in self.file.accounts.iter().enumerate() {
            let state = if account.enabled { "✓" } else { "○" };
            let discovered = account.discovered_models.len();
            let usable = account.usable_model_count();
            let routes = if account.enabled && usable == 0 {
                format!(
                    "{discovered} discovered, 0 usable routes — WARNING: enabled with no routes"
                )
            } else {
                format!("{discovered} discovered, {usable} usable route(s)")
            };
            lines.push(format!(
                "  {}. {} {} — {} — {}",
                index + 1,
                state,
                account.name,
                account.provider.display_name(),
                routes
            ));
        }
        lines.push(String::new());
        lines.push("Fallback chain:".to_owned());
        if self.file.fallback_chain.is_empty() {
            lines.push("  (not configured)".to_owned());
        } else {
            for (index, route) in self.fallback_routes().iter().enumerate() {
                lines.push(format!("  {}. {}", index + 1, route.display_name()));
            }
        }
        lines.push(String::new());
        lines.push(
            "Use `/connect refresh <name>` to validate discovery, `/connect models <name> <model-a,model-b>` to set explicit routes, or `/connect status` for diagnostics."
                .to_owned(),
        );
        lines.join("\n")
    }

    pub fn format_model_routes(&self) -> String {
        let routes = self.all_model_routes();
        if routes.is_empty() {
            return "No model routes are available. Open `/connect` to add an account and refresh its models."
                .to_owned();
        }
        let preferences = &self.file.model_preferences;
        let mut lines = vec!["Model routes:".to_owned()];
        for heading in ["Recent", "Favorites", "All routes"] {
            lines.push(String::new());
            lines.push(format!("{heading}:"));
            let selected: Vec<&ResolvedRoute> = match heading {
                "Recent" => preferences
                    .recents
                    .iter()
                    .filter_map(|route_id| routes.iter().find(|route| &route.route_id == route_id))
                    .collect(),
                "Favorites" => preferences
                    .favorites
                    .iter()
                    .filter_map(|route_id| routes.iter().find(|route| &route.route_id == route_id))
                    .collect(),
                _ => routes.iter().collect(),
            };
            let mut count = 0;
            for route in selected {
                count += 1;
                lines.push(format!("  {} — {}", route.route_id, route.display_name()));
            }
            if count == 0 {
                lines.push("  (none)".to_owned());
            }
        }
        lines.push(String::new());
        lines.push("Select for this session with `/models <route-id>`.".to_owned());
        lines.join("\n")
    }

    pub fn format_account(account: &AccountEntry) -> String {
        format!(
            "{} ({}) - {}",
            account.name,
            account.provider.as_str(),
            if account.enabled {
                "enabled"
            } else {
                "disabled"
            }
        )
    }
    pub fn format_error(error: &anyhow::Error) -> String {
        format!("Error: {error}")
    }
    pub fn format_success(message: &str) -> String {
        format!("✓ {message}")
    }

    fn reload(&mut self) -> Result<()> {
        self.file = load_accounts()?;
        Ok(())
    }
}

fn resolve_route(account: &AccountEntry, model_id: &str) -> ResolvedRoute {
    ResolvedRoute {
        route_id: storage::route_id(&account.id, model_id),
        account_id: account.id.clone(),
        account_name: account.name.clone(),
        provider: account.provider.clone(),
        model_id: model_id.to_owned(),
        base_url: account
            .base_url
            .clone()
            .or_else(|| account.provider.default_base_url().map(str::to_owned))
            .unwrap_or_default(),
        credential: account.auth.credential().map(str::to_owned),
        context_window: account
            .discovered_models
            .iter()
            .find(|model| model.id == model_id)
            .and_then(|model| model.context_window),
    }
}

pub(crate) fn catalog_entry_for_route<'a>(
    route: &ResolvedRoute,
    models: &'a indexmap::IndexMap<String, crate::agent::config::ModelEntry>,
) -> Option<&'a crate::agent::config::ModelEntry> {
    models
        .get(&route.model_id)
        .or_else(|| models.values().find(|entry| entry.model == route.model_id))
}

impl std::fmt::Display for AccountManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} account(s), {} enabled",
            self.total_count(),
            self.enabled_count()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static ROUTING_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn test_account(
        id: &str,
        name: &str,
        provider: &str,
        base_url: Option<&str>,
        models: &[&str],
    ) -> AccountEntry {
        AccountEntry {
            id: id.into(),
            name: name.into(),
            provider: ProviderId::parse(provider),
            auth: storage::AccountAuth::ApiKey {
                secret: format!("key-{id}"),
            },
            enabled: true,
            base_url: base_url.map(str::to_owned),
            model_allowlist: models.iter().map(|model| (*model).to_owned()).collect(),
            discovered_models: vec![],
            models_refreshed_at: None,
            created_at: None,
            cost_tier: None,
        }
    }

    #[test]
    fn snapshot_never_contains_credentials() {
        let file = AccountsFile {
            accounts: vec![AccountEntry {
                id: "account-a".into(),
                name: "Zen A".into(),
                provider: ProviderId::parse("zen"),
                auth: storage::AccountAuth::ApiKey {
                    secret: "sk-secret".into(),
                },
                enabled: true,
                base_url: None,
                model_allowlist: vec!["model-a".into()],
                discovered_models: vec![],
                models_refreshed_at: None,
                created_at: None,
                cost_tier: None,
            }],
            ..AccountsFile::default()
        };
        let snapshot = AccountManager { file }.snapshot();
        let json = serde_json::to_string(&snapshot).unwrap();
        assert!(!json.contains("sk-secret"));
        assert!(json.contains("api_key"));
    }

    #[test]
    fn fallback_routes_preserve_requested_account_and_model_order() {
        fn account(id: &str, name: &str, provider: &str, model: &str) -> AccountEntry {
            test_account(id, name, provider, None, &[model])
        }
        let accounts = vec![
            account("zen-a", "Zen A", "zen", "claude"),
            account("go-a", "Go A", "go", "kimi"),
            account("zen-b", "Zen B", "zen", "claude"),
            account("openai", "OpenAI", "openai", "gpt-5"),
            AccountEntry {
                auth: storage::AccountAuth::None,
                ..account("ollama", "Ollama", "ollama", "local")
            },
        ];
        let fallback_chain = accounts
            .iter()
            .map(|account| FallbackRoute {
                account_id: account.id.clone(),
                model_id: account.model_allowlist[0].clone(),
                enabled: true,
            })
            .collect();
        let manager = AccountManager {
            file: AccountsFile {
                accounts,
                fallback_chain,
                ..AccountsFile::default()
            },
        };
        assert_eq!(
            manager
                .fallback_routes()
                .iter()
                .map(|route| route.route_id.as_str())
                .collect::<Vec<_>>(),
            [
                "zen-a::claude",
                "go-a::kimi",
                "zen-b::claude",
                "openai::gpt-5",
                "ollama::local"
            ]
        );
    }

    #[test]
    fn primary_route_does_not_require_discovered_models() {
        let manager = AccountManager {
            file: AccountsFile {
                accounts: vec![test_account(
                    "empty-catalog-primary",
                    "Primary",
                    "custom",
                    Some("https://provider.example/v1/"),
                    &[],
                )],
                ..AccountsFile::default()
            },
        };

        let route = manager
            .find_enabled_route_with_credential(
                "https://provider.example/v1",
                "model-not-yet-discovered",
                Some("key-empty-catalog-primary"),
            )
            .expect("empty model metadata should accept the active model");

        assert_eq!(
            route.route_id,
            "empty-catalog-primary::model-not-yet-discovered"
        );
        assert!(!route.route_id.contains("key-empty-catalog-primary"));
    }

    #[test]
    fn unmatched_primary_key_does_not_retain_route_details() {
        let key = secret_free_primary_key(
            "https://user:secret@provider.example/v1?token=sensitive",
            "private-model",
        );
        assert!(key.starts_with("session-primary::"));
        assert!(!key.contains("secret"));
        assert!(!key.contains("sensitive"));
        assert!(!key.contains("private-model"));
    }

    #[test]
    fn runtime_plan_skips_cooled_unmatched_primary() {
        let _guard = ROUTING_TEST_LOCK.lock().unwrap();
        let fallback = test_account(
            "unmatched-primary-fallback",
            "Fallback",
            "custom",
            Some("https://fallback.example/v1"),
            &["fallback-model"],
        );
        let manager = AccountManager {
            file: AccountsFile {
                accounts: vec![fallback],
                fallback_chain: vec![FallbackRoute {
                    account_id: "unmatched-primary-fallback".into(),
                    model_id: "fallback-model".into(),
                    enabled: true,
                }],
                ..AccountsFile::default()
            },
        };
        let now = Instant::now();
        let primary_key = secret_free_primary_key("https://direct.example/v1", "direct-model");
        mark_route_cooldown_at(&primary_key, "quota_exhausted", Some(300), now);

        let plan = manager.runtime_route_plan_at(
            "https://direct.example/v1",
            "direct-model",
            Some("direct-secret"),
            now,
        );

        assert!(plan.primary.is_none());
        assert!(!plan.start_with_primary);
        assert_eq!(
            plan.fallback_routes
                .first()
                .map(|route| route.route_id.as_str()),
            Some("unmatched-primary-fallback::fallback-model")
        );
    }

    #[test]
    fn runtime_plan_reports_exhaustion_instead_of_reusing_cooled_primary() {
        let _guard = ROUTING_TEST_LOCK.lock().unwrap();
        let manager = AccountManager {
            file: AccountsFile::default(),
        };
        let now = Instant::now();
        let primary_key =
            secret_free_primary_key("https://exhausted.example/v1", "exhausted-model");
        mark_route_cooldown_at(&primary_key, "quota_exhausted", Some(120), now);

        let plan = manager.runtime_route_plan_at(
            "https://exhausted.example/v1",
            "exhausted-model",
            Some("not-retained"),
            now,
        );

        assert!(plan.is_exhausted());
    }

    #[test]
    fn quota_cooldown_skips_every_route_on_failed_account_only() {
        let _guard = ROUTING_TEST_LOCK.lock().unwrap();
        let account_a = test_account(
            "quota-scope-a",
            "Quota Scope A",
            "custom",
            Some("https://shared-provider.example/v1"),
            &["primary-model", "alternate-model"],
        );
        let account_b = test_account(
            "quota-scope-b",
            "Quota Scope B",
            "custom",
            Some("https://shared-provider.example/v1"),
            &["alternate-model"],
        );
        let manager = AccountManager {
            file: AccountsFile {
                accounts: vec![account_a, account_b],
                fallback_chain: vec![
                    FallbackRoute {
                        account_id: "quota-scope-a".into(),
                        model_id: "alternate-model".into(),
                        enabled: true,
                    },
                    FallbackRoute {
                        account_id: "quota-scope-b".into(),
                        model_id: "alternate-model".into(),
                        enabled: true,
                    },
                ],
                ..AccountsFile::default()
            },
        };
        let now = Instant::now();
        mark_route_cooldown_at(
            "quota-scope-a::primary-model",
            "quota_exhausted",
            Some(120),
            now,
        );

        let plan = manager.runtime_route_plan_at(
            "https://shared-provider.example/v1",
            "primary-model",
            Some("key-quota-scope-a"),
            now,
        );

        assert!(!plan.start_with_primary);
        assert_eq!(
            plan.fallback_routes
                .iter()
                .map(|route| route.route_id.as_str())
                .collect::<Vec<_>>(),
            ["quota-scope-b::alternate-model"]
        );
        assert!(!route_is_available_at(
            "quota-scope-a::alternate-model",
            now + Duration::from_secs(899)
        ));
        assert!(route_is_available_at(
            "quota-scope-a::alternate-model",
            now + Duration::from_secs(901)
        ));
    }

    #[test]
    fn late_in_flight_success_does_not_clear_an_account_quota_cooldown() {
        let _guard = ROUTING_TEST_LOCK.lock().unwrap();
        let now = Instant::now();
        mark_route_cooldown_at(
            "late-success-account::primary",
            "quota_exhausted",
            Some(120),
            now,
        );
        mark_route_success_at(
            "late-success-account::primary",
            "late-success-account::alternate",
            now + Duration::from_secs(1),
            Duration::from_secs(60),
        );

        assert!(!route_is_available_at(
            "late-success-account::alternate",
            now + Duration::from_secs(2)
        ));
    }

    #[test]
    fn temporary_rate_limit_remains_route_scoped() {
        let _guard = ROUTING_TEST_LOCK.lock().unwrap();
        let account_a = test_account(
            "rate-scope-a",
            "Rate Scope A",
            "custom",
            Some("https://rate-provider.example/v1"),
            &["primary-model", "alternate-model"],
        );
        let manager = AccountManager {
            file: AccountsFile {
                accounts: vec![account_a],
                fallback_chain: vec![FallbackRoute {
                    account_id: "rate-scope-a".into(),
                    model_id: "alternate-model".into(),
                    enabled: true,
                }],
                ..AccountsFile::default()
            },
        };
        let now = Instant::now();
        mark_route_cooldown_at(
            "rate-scope-a::primary-model",
            "rate_limited",
            Some(300),
            now,
        );

        let plan = manager.runtime_route_plan_at(
            "https://rate-provider.example/v1",
            "primary-model",
            Some("key-rate-scope-a"),
            now,
        );

        assert!(!plan.start_with_primary);
        assert_eq!(
            plan.fallback_routes
                .first()
                .map(|route| route.route_id.as_str()),
            Some("rate-scope-a::alternate-model")
        );
    }

    #[test]
    fn runtime_plan_cools_primary_deduplicates_and_prefers_sticky_fallback() {
        let _guard = ROUTING_TEST_LOCK.lock().unwrap();
        let primary = test_account(
            "route-plan-primary",
            "Primary",
            "custom",
            Some("https://primary.example/v1"),
            &[],
        );
        let fallback_a = test_account(
            "route-plan-a",
            "Fallback A",
            "custom",
            Some("https://a.example/v1"),
            &["fallback-model"],
        );
        let fallback_b = test_account(
            "route-plan-b",
            "Fallback B",
            "custom",
            Some("https://b.example/v1"),
            &["fallback-model"],
        );
        let mut fallback_duplicate = test_account(
            "route-plan-a-duplicate",
            "Fallback A Duplicate",
            "custom",
            Some("https://a.example/v1/"),
            &["fallback-model"],
        );
        fallback_duplicate.auth = fallback_a.auth.clone();
        let manager = AccountManager {
            file: AccountsFile {
                accounts: vec![primary, fallback_a, fallback_duplicate, fallback_b],
                fallback_chain: vec![
                    FallbackRoute {
                        account_id: "route-plan-a".into(),
                        model_id: "fallback-model".into(),
                        enabled: true,
                    },
                    FallbackRoute {
                        account_id: "route-plan-a-duplicate".into(),
                        model_id: "fallback-model".into(),
                        enabled: true,
                    },
                    FallbackRoute {
                        account_id: "route-plan-b".into(),
                        model_id: "fallback-model".into(),
                        enabled: true,
                    },
                ],
                ..AccountsFile::default()
            },
        };
        let now = Instant::now();
        mark_route_cooldown_at(
            "route-plan-primary::active-model",
            "quota_exhausted",
            Some(300),
            now,
        );
        mark_route_cooldown_at(
            "route-plan-b::fallback-model",
            "rate_limited",
            Some(300),
            now,
        );
        mark_route_success_at(
            "route-plan-primary::active-model",
            "route-plan-a::fallback-model",
            now,
            Duration::from_secs(60),
        );

        let plan = manager.runtime_route_plan_at(
            "https://primary.example/v1",
            "active-model",
            Some("key-route-plan-primary"),
            now,
        );

        assert!(!plan.start_with_primary);
        assert_eq!(
            plan.primary.as_ref().map(|route| route.route_id.as_str()),
            Some("route-plan-primary::active-model")
        );
        assert_eq!(
            plan.fallback_routes
                .iter()
                .map(|route| route.route_id.as_str())
                .collect::<Vec<_>>(),
            ["route-plan-a::fallback-model"]
        );

        let expired_plan = manager.runtime_route_plan_at(
            "https://primary.example/v1",
            "active-model",
            Some("key-route-plan-primary"),
            now + Duration::from_secs(901),
        );
        assert!(expired_plan.start_with_primary);
        assert_eq!(expired_plan.fallback_routes.len(), 2);
    }
}
