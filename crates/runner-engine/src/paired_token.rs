//! The token of the saved pairing goes to the Hub it was paired with and nowhere else.

use crate::{
    api_url_with_scheme, normalize_api_url, profile_string, redact_worker_response, RunnerError,
    TokenStore, OFFICIAL_HUB_URL,
};
use serde_json::{json, Value};
use std::fmt;
use url::{Host, Url};

/// Scheme, host and effective port of a Hub URL, in the one form that equal
/// origins share. None where there is none.
///
/// The URL is read as the request itself reads it. Case, the scheme's own port,
/// one dot at the end of a host name, the spelling of an IP address and the two
/// spellings of an international name make no difference. Nothing is looked up:
/// `localhost`, `127.0.0.1` and `[::1]` are three hosts, and two ports of one
/// host are two origins. A URL with a user name or a backslash before its path
/// has no origin here, because programs do not agree on which host it names.
fn hub_origin(api_url: &str) -> Option<String> {
    let written = api_url_with_scheme(api_url);
    let (_, rest) = written.split_once("://")?;
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if authority.is_empty() || authority.contains(['@', '\\']) {
        return None;
    }
    let url = Url::parse(&normalize_api_url(api_url).ok()?).ok()?;
    let host = match url.host()? {
        Host::Domain(name) => name.strip_suffix('.').unwrap_or(name).to_string(),
        address => address.to_string(),
    };
    if host.is_empty() {
        return None;
    }
    Some(format!(
        "{}://{host}:{}",
        url.scheme(),
        url.port_or_known_default()?
    ))
}

const RECORD_VERSION: u64 = 1;

/// Whether two Hub URLs name the same origin. A URL without an origin equals nothing.
pub fn same_hub_origin(one: &str, other: &str) -> bool {
    hub_origin(one).is_some_and(|origin| hub_origin(other) == Some(origin))
}

fn hub_missing() -> RunnerError {
    RunnerError::new(
        "pairing_hub_missing",
        "Saved pairing is missing its Hub address. Pair this Runner again.",
    )
}

/// The saved pairing's token together with the origin of the Hub that issued it.
///
/// Both are stored as one record, with the runner they were issued for, so no
/// other program can change one without the others. The text of the token can only be had for a destination, so
/// whoever sends it has asked whether it may go there.
#[derive(Clone, Eq, PartialEq)]
pub struct PairedToken {
    secret: String,
    hub: Option<String>,
    runner: Option<String>,
}

impl PairedToken {
    /// None where the token is blank. Without a usable Hub address the token is
    /// sent nowhere and cannot be stored.
    pub fn new(secret: &str, api_url: Option<&str>) -> Option<Self> {
        let secret = secret.trim();
        (!secret.is_empty()).then(|| Self {
            secret: secret.to_string(),
            hub: api_url
                .filter(|address| !address.trim().is_empty())
                .and_then(hub_origin),
            runner: None,
        })
    }

    /// The same token with the runner that it was issued for.
    pub fn of_runner(self, runner_id: &str) -> Self {
        let runner = Some(runner_id.trim().to_string()).filter(|runner| !runner.is_empty());
        Self { runner, ..self }
    }

    /// The record to keep in the credential store. There is none without a Hub.
    pub fn to_stored(&self) -> Result<String, RunnerError> {
        let hub = self.hub.as_deref().ok_or_else(hub_missing)?;
        Ok(json!({
            "version": RECORD_VERSION,
            "token": self.secret,
            "hub": hub,
            "runner_id": self.runner,
        })
        .to_string())
    }

    /// Reads what the credential store holds. An item from before the record is
    /// the bare token, which has no Hub until `load_paired_token` gives it one.
    pub fn from_stored(stored: &str) -> Result<Option<Self>, RunnerError> {
        if !stored.trim_start().starts_with('{') {
            return Ok(Self::new(stored, None));
        }
        serde_json::from_str::<Value>(stored)
            .ok()
            .filter(|record| record["version"] == RECORD_VERSION)
            .and_then(|record| {
                Self::new(record["token"].as_str()?, record["hub"].as_str())
                    .map(|token| token.of_runner(record["runner_id"].as_str().unwrap_or_default()))
            })
            .filter(|token| token.hub.is_some())
            .map(Some)
            .ok_or_else(|| {
                RunnerError::new(
                    "pairing_record_invalid",
                    "Saved pairing cannot be read. Pair this Runner again.",
                )
            })
    }

    /// The token, if `api_url` is the Hub that this machine was paired with.
    /// Pass the URL as it was given, not one that a parser has rewritten.
    pub fn for_hub(&self, api_url: &str) -> Result<&str, RunnerError> {
        let hub = self.hub.as_ref().ok_or_else(hub_missing)?;
        if hub_origin(api_url).as_ref() != Some(hub) {
            return Err(RunnerError::new(
                "pairing_hub_mismatch",
                "This is not the Hub this machine is paired with. Check the Hub address, or pair this Runner again.",
            ));
        }
        Ok(&self.secret)
    }

    /// Takes the token and other credentials out of a Hub answer.
    pub fn redact(&self, body: Value) -> Value {
        redact_worker_response(body, std::slice::from_ref(&self.secret))
    }
}

/// The saved token, if the saved profile still belongs to it.
///
/// The profile is a file that the Python command line writes too, when it pairs
/// on its own, and an interrupted pairing can leave an old one. Its Hub and its
/// runner are compared with those of the token and never replace them.
///
/// An item from before the record does not say which Hub issued it, and the
/// profile is no proof. Asking a Hub would hand it the token. So the item is used
/// only where the profile names the official Hub, which is no stranger, and is
/// then stored with that origin. Everywhere else this machine is paired again.
pub fn load_paired_token<T: TokenStore>(
    profile: Option<&Value>,
    tokens: &T,
) -> Result<Option<PairedToken>, RunnerError> {
    let Some(token) = tokens.load_runner_token()? else {
        return Ok(None);
    };
    let named = profile_string(profile, "api_url")
        .and_then(|address| hub_origin(&address))
        .ok_or_else(hub_missing)?;
    let runner = profile_string(profile, "runner_id");
    let changed = || {
        RunnerError::new(
            "pairing_hub_changed",
            "The saved connection is not the one this app was paired with. Pair this Runner again.",
        )
    };
    if let Some(hub) = &token.hub {
        return if *hub == named && token.runner == runner {
            Ok(Some(token))
        } else {
            Err(changed())
        };
    }
    if hub_origin(OFFICIAL_HUB_URL).as_ref() != Some(&named) {
        return Err(RunnerError::new(
            "pairing_origin_unknown",
            "An earlier version saved this connection without its Hub. Pair this Runner again.",
        ));
    }
    // The app saves its profile without a token, so another token there means
    // that the command line paired since, and the profile is not this item's.
    if profile_string(profile, "access_token").is_some_and(|other| other != token.secret) {
        return Err(changed());
    }
    let bound = PairedToken {
        hub: Some(named),
        runner,
        ..token
    };
    tokens.save_runner_token(&bound)?;
    Ok(Some(bound))
}

impl fmt::Debug for PairedToken {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PairedToken")
            .field("secret", &"[redacted]")
            .field("hub", &self.hub)
            .field("runner", &self.runner)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{build_hub_json_request, HubMethod};

    const SECRET: &str = "paired-token-that-stays-secret";

    fn attach(paired: Option<&str>, asked: &str) -> Result<String, RunnerError> {
        let token = PairedToken::new(SECRET, paired).expect("a token");
        build_hub_json_request(HubMethod::Get, asked, "/v1/runs/run", None, None)
            .and_then(|request| request.with_paired_token(&token))
            .map(|request| request.authorization_header().expect("a token is attached"))
    }

    #[test]
    fn the_token_goes_to_its_own_hub_however_that_is_written() {
        for (paired, asked) in [
            ("https://hub.example", "https://HUB.Example:443/"),
            ("https://hub.example/", "https://hub.example./base"),
            ("https://hub.example:443", " https://hub.example "),
            ("https://hub.example", "hub.example"),
            ("http://localhost", "http://LOCALHOST:80"),
            ("http://localhost:8000", "localhost:8000"),
            ("http://127.0.0.1:8000", "http://127.0.0.1:8000/x"),
            ("http://127.0.0.1:8000", "http://127.1:8000"),
            ("http://127.0.0.1:8000", "http://0x7f000001:8000"),
            ("http://[::1]:8000", "http://[0:0:0:0:0:0:0:1]:8000"),
            ("https://[2001:DB8::1]", "https://[2001:db8:0::1]:443"),
            (
                "https://b\u{fc}cher.example",
                "https://XN--BCHER-KVA.example",
            ),
            // After the path has begun, both signs are ordinary text.
            ("https://hub.example", "https://hub.example/a@b\\c"),
        ] {
            assert_eq!(
                attach(Some(paired), asked).as_deref(),
                Ok("Bearer paired-token-that-stays-secret"),
                "{paired} and {asked}"
            );
        }
    }

    #[test]
    fn the_token_goes_nowhere_else() {
        for (paired, asked) in [
            ("https://hub.example", "https://different.example"),
            ("https://hub.example", ""),
            ("https://hub.example", "https://hub.example.evil.example"),
            ("https://hub.example", "https://sub.hub.example"),
            ("https://hub.example", "https://hub.example:8443"),
            ("https://localhost", "http://localhost"),
            ("https://localhost:80", "http://localhost:80"),
            ("http://127.0.0.1:8000", "http://127.0.0.1:8001"),
            ("http://localhost:8000", "http://127.0.0.1:8000"),
            ("http://localhost:8000", "http://[::1]:8000"),
            ("http://[::1]:8000", "http://127.0.0.1:8000"),
            ("https://hub.example", "https://hub.example@evil.example"),
            ("https://hub.example", "https://user:pw@hub.example"),
            ("https://hub.example", "https://@hub.example"),
            ("https://hub.example", "https://hub.example\\path"),
            ("https://hub.example", "https://hub.example\\@evil.example"),
            ("https://hub.example", "https://evil.example\\@hub.example"),
            ("https://hub.example", "https:///hub.example"),
            // The same doubtful URL twice is still doubtful.
            ("https://user@hub.example", "https://user@hub.example"),
        ] {
            let error = attach(Some(paired), asked).expect_err(asked);
            assert!(
                ["pairing_hub_mismatch", "pairing_hub_missing"].contains(&error.code()),
                "{paired} and {asked}: {error}"
            );
            for secret in [SECRET, "pw"] {
                assert!(!error.message().contains(secret));
            }
        }
        // These name no Hub at all, so there is no request to attach a token to.
        for asked in ["https://hub.example:99999", "http://hub.example"] {
            let error = attach(Some("https://hub.example"), asked).expect_err(asked);
            assert_eq!(error.code(), "hub_url_invalid");
        }
    }

    #[test]
    fn a_pairing_without_a_hub_address_sends_its_token_nowhere() {
        for paired in [None, Some(""), Some("  "), Some("http://hub.example")] {
            for asked in ["", "https://api.infergrade.com", "http://hub.example"] {
                let token = PairedToken::new(SECRET, paired).expect("a token");
                let error = token.for_hub(asked).expect_err("no Hub");
                assert_eq!(error.code(), "pairing_hub_missing");
            }
        }
        assert!(PairedToken::new("  ", Some("https://hub.example")).is_none());
    }

    const HUB: &str = "https://hub.example";

    /// The credential store as the app has it: one text, whatever wrote it.
    struct StoredText(std::sync::Mutex<Option<String>>);

    impl StoredText {
        fn holding(text: &str) -> Self {
            Self(std::sync::Mutex::new(Some(text.to_string())))
        }
        fn text(&self) -> String {
            self.0.lock().unwrap().clone().unwrap()
        }
    }

    impl TokenStore for StoredText {
        fn save_runner_token(&self, token: &PairedToken) -> Result<(), RunnerError> {
            *self.0.lock().unwrap() = Some(token.to_stored()?);
            Ok(())
        }
        fn load_runner_token(&self) -> Result<Option<PairedToken>, RunnerError> {
            let text = self.0.lock().unwrap().clone().unwrap_or_default();
            PairedToken::from_stored(&text)
        }
        fn clear_runner_token(&self) -> Result<bool, RunnerError> {
            Ok(self.0.lock().unwrap().take().is_some())
        }
    }

    fn load(store: &StoredText, profile: Value) -> Result<Option<PairedToken>, String> {
        load_paired_token(Some(&profile), store).map_err(|error| error.code().to_string())
    }

    #[test]
    fn a_stored_token_keeps_its_own_hub_whatever_the_profile_says() {
        let token = PairedToken::new(SECRET, Some(HUB)).expect("a token");
        let store = StoredText::holding(&token.to_stored().expect("a record"));
        let before = store.text();
        let same = json!({"api_url": "https://HUB.example.:443/base"});
        assert_eq!(load(&store, same), Ok(Some(token)));
        for (profile, code) in [
            (
                json!({"api_url": "https://b.example"}),
                "pairing_hub_changed",
            ),
            (
                json!({"api_url": "https://hub.example:8443"}),
                "pairing_hub_changed",
            ),
            (json!({"runner_id": "runner"}), "pairing_hub_missing"),
        ] {
            assert_eq!(load(&store, profile), Err(code.to_string()));
        }
        assert_eq!(
            load_paired_token(None, &store).unwrap_err().code(),
            "pairing_hub_missing"
        );
        assert_eq!(store.text(), before);
    }

    #[test]
    fn a_stored_token_belongs_to_the_runner_it_was_issued_for() {
        let token = PairedToken::new(SECRET, Some(HUB)).expect("a token");
        let token = token.of_runner("runner_a");
        let store = StoredText::holding(&token.to_stored().expect("a record"));
        let of = |runner: &str| json!({"api_url": HUB, "runner_id": runner});
        assert_eq!(load(&store, of("runner_a")), Ok(Some(token)));
        for profile in [of("runner_b"), of(""), json!({"api_url": HUB})] {
            assert_eq!(
                load(&store, profile),
                Err("pairing_hub_changed".to_string())
            );
        }
    }

    #[test]
    fn an_old_item_is_adopted_once_for_the_official_hub() {
        for profile in [
            json!({"api_url": OFFICIAL_HUB_URL, "runner_id": "runner_a"}),
            json!({"api_url": "https://API.infergrade.com:443/", "runner_id": "runner_a", "access_token": SECRET}),
        ] {
            let store = StoredText::holding(SECRET);
            let token = load(&store, profile).unwrap().expect("a token");
            assert_eq!(token.for_hub(OFFICIAL_HUB_URL), Ok(SECRET));
            assert!(token.for_hub(HUB).is_err());
            assert_eq!(PairedToken::from_stored(&store.text()), Ok(Some(token)));
            assert_eq!(
                load(&store, json!({"api_url": HUB, "runner_id": "runner_a"})),
                Err("pairing_hub_changed".to_string())
            );
        }
    }

    #[test]
    fn an_old_item_is_not_used_for_any_other_hub() {
        for (profile, code) in [
            (json!({"api_url": HUB}), "pairing_origin_unknown"),
            // The same token beside the address proves nothing either.
            (
                json!({"api_url": HUB, "access_token": SECRET}),
                "pairing_origin_unknown",
            ),
            (
                json!({"api_url": "http://localhost:8000"}),
                "pairing_origin_unknown",
            ),
            (
                json!({"api_url": "https://api.infergrade.com:8443"}),
                "pairing_origin_unknown",
            ),
            (
                json!({"api_url": "https://api.infergrade.com.evil.example"}),
                "pairing_origin_unknown",
            ),
            // The command line saved this one, with the token that it was given.
            (
                json!({"api_url": OFFICIAL_HUB_URL, "access_token": "another"}),
                "pairing_hub_changed",
            ),
            // No address is not the official one.
            (json!({"api_url": " "}), "pairing_hub_missing"),
            (
                json!({"api_url": "http://b.example"}),
                "pairing_hub_missing",
            ),
        ] {
            let store = StoredText::holding(SECRET);
            assert_eq!(load(&store, profile), Err(code.to_string()));
            assert_eq!(store.text(), SECRET);
        }
    }

    #[test]
    fn no_record_without_a_hub_and_no_guess_at_a_damaged_one() {
        let unbound = PairedToken::new(SECRET, None).expect("a token");
        assert_eq!(
            unbound.to_stored().unwrap_err().code(),
            "pairing_hub_missing"
        );
        assert_eq!(PairedToken::from_stored("  "), Ok(None));
        for damaged in [
            "{",
            "{}",
            r#"{"version":2,"token":"t","hub":"https://hub.example"}"#,
            r#"{"version":1,"token":"t"}"#,
            r#"{"version":1,"token":" ","hub":"https://hub.example"}"#,
            r#"{"version":1,"token":"t","hub":"https://user@hub.example"}"#,
        ] {
            let error = PairedToken::from_stored(damaged).expect_err(damaged);
            assert_eq!(error.code(), "pairing_record_invalid");
        }
    }

    #[test]
    fn debug_does_not_show_the_token() {
        let token = PairedToken::new(SECRET, Some("https://hub.example")).expect("a token");
        assert!(!format!("{token:?}").contains(SECRET));
    }
}
