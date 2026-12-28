//! The token of the saved pairing goes to the Hub it was paired with and nowhere else.

use crate::{
    api_url_with_scheme, normalize_api_url, profile_string, redact_worker_response, RunnerError,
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

/// Who this machine is to its Hub: the token of the saved pairing, the Hub that
/// issued it and the runner that it was issued for.
///
/// The three are stored as one record, so no other program can change one
/// without the others, and all three are read from it. The text of the token can
/// only be had for a destination, so whoever sends it has asked whether it may
/// go there.
#[derive(Clone, Eq, PartialEq)]
pub struct PairedToken {
    secret: String,
    hub: String,
    runner_id: String,
}

impl PairedToken {
    pub fn new(secret: &str, api_url: &str, runner_id: &str) -> Result<Self, RunnerError> {
        let (secret, runner_id) = (secret.trim(), runner_id.trim());
        if secret.is_empty() {
            return Err(RunnerError::new(
                "pairing_token_missing",
                "Hub pairing response did not include a runner token.",
            ));
        }
        if api_url.trim().is_empty() || hub_origin(api_url).is_none() {
            return Err(RunnerError::new(
                "pairing_hub_missing",
                "Hub pairing response did not include a usable Hub address.",
            ));
        }
        if runner_id.is_empty() {
            return Err(RunnerError::new(
                "pairing_runner_missing",
                "Hub pairing response did not include a runner.",
            ));
        }
        Ok(Self {
            secret: secret.to_string(),
            hub: normalize_api_url(api_url)?,
            runner_id: runner_id.to_string(),
        })
    }

    /// The address of the Hub that issued the token.
    pub fn hub(&self) -> &str {
        &self.hub
    }

    /// The runner that the token was issued for. A Hub refuses the token for another.
    pub fn runner_id(&self) -> &str {
        &self.runner_id
    }

    /// The record to keep in the credential store.
    pub fn to_stored(&self) -> String {
        json!({
            "version": RECORD_VERSION,
            "token": self.secret,
            "hub": self.hub,
            "runner_id": self.runner_id,
        })
        .to_string()
    }

    /// Reads what a credential store holds. None for a blank text.
    ///
    /// Earlier versions stored the bare token, which says neither which Hub issued
    /// it nor for which runner. Nothing else on the machine proves that: an
    /// interrupted pairing or another program can have left the profile beside it,
    /// and asking a Hub would hand it the token. So it is never used and never
    /// changed here. It stays until this machine is paired again.
    pub fn read(stored: &str) -> Result<Option<Self>, RunnerError> {
        let stored = stored.trim();
        if stored.is_empty() {
            return Ok(None);
        }
        if !stored.starts_with('{') {
            return Err(RunnerError::new(
                "pairing_origin_unknown",
                "An earlier version saved this connection without its Hub. Pair this Runner again.",
            ));
        }
        serde_json::from_str::<Value>(stored)
            .ok()
            .filter(|record| record["version"] == RECORD_VERSION)
            .and_then(|record| {
                let field = |name: &str| record[name].as_str().unwrap_or_default();
                Self::new(field("token"), field("hub"), field("runner_id")).ok()
            })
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
        if !same_hub_origin(&self.hub, api_url) {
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

    /// The profile of this pairing. What the saved file adds, such as the label,
    /// counts only while the file is about this runner: the Python command line
    /// writes it too, and an interrupted pairing can leave an old one.
    pub fn profile(&self, saved: Option<&Value>) -> Value {
        let own = profile_string(saved, "runner_id").as_deref() == Some(&self.runner_id)
            && profile_string(saved, "api_url")
                .is_some_and(|address| same_hub_origin(&self.hub, &address));
        let mut profile = saved.filter(|_| own).cloned().unwrap_or_else(|| json!({}));
        if let Some(fields) = profile.as_object_mut() {
            fields.remove("access_token");
        }
        profile["api_url"] = json!(self.hub);
        profile["runner_id"] = json!(self.runner_id);
        profile
    }
}

impl fmt::Debug for PairedToken {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PairedToken")
            .field("secret", &"[redacted]")
            .field("hub", &self.hub)
            .field("runner_id", &self.runner_id)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{build_hub_json_request, HubMethod};

    const SECRET: &str = "paired-token-that-stays-secret";

    fn attach(paired: &str, asked: &str) -> Result<String, RunnerError> {
        let token = PairedToken::new(SECRET, paired, "runner_a")?;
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
                attach(paired, asked).as_deref(),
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
            let error = attach(paired, asked).expect_err(asked);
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
            let error = attach("https://hub.example", asked).expect_err(asked);
            assert_eq!(error.code(), "hub_url_invalid");
        }
    }

    #[test]
    fn there_is_no_pairing_without_a_token_a_hub_and_a_runner() {
        for (secret, hub, runner, code) in [
            (" ", HUB, "runner_a", "pairing_token_missing"),
            (SECRET, "", "runner_a", "pairing_hub_missing"),
            (
                SECRET,
                "http://hub.example",
                "runner_a",
                "pairing_hub_missing",
            ),
            (
                SECRET,
                "https://u@hub.example",
                "runner_a",
                "pairing_hub_missing",
            ),
            (SECRET, HUB, " ", "pairing_runner_missing"),
        ] {
            let error = PairedToken::new(secret, hub, runner).expect_err(code);
            assert_eq!(error.code(), code);
        }
    }

    const HUB: &str = "https://hub.example";

    fn paired() -> PairedToken {
        PairedToken::new(SECRET, HUB, "runner_a").expect("a token")
    }

    #[test]
    fn a_record_is_read_as_it_was_written() {
        assert_eq!(PairedToken::read(&paired().to_stored()), Ok(Some(paired())));
        assert_eq!(PairedToken::read("  "), Ok(None));
    }

    #[test]
    fn the_profile_adds_to_a_pairing_only_where_it_is_about_the_same_runner() {
        let own = json!({"api_url": "https://HUB.example", "runner_id": "runner_a",
            "label": "Study", "access_token": SECRET});
        assert_eq!(
            paired().profile(Some(&own)),
            json!({"api_url": "https://hub.example/", "runner_id": "runner_a", "label": "Study"})
        );
        let bare = json!({"api_url": "https://hub.example/", "runner_id": "runner_a"});
        assert_eq!(paired().profile(None), bare);
        for other in [
            json!({"api_url": HUB, "runner_id": "runner_b", "label": "CLI", "access_token": "b"}),
            json!({"api_url": "https://b.example", "runner_id": "runner_a", "label": "B"}),
            json!("damaged"),
        ] {
            assert_eq!(paired().profile(Some(&other)), bare);
        }
    }

    #[test]
    fn a_bare_token_of_an_earlier_version_is_nobodys() {
        let error = PairedToken::read(SECRET).expect_err("no owner");
        assert_eq!(error.code(), "pairing_origin_unknown");
        assert!(!error.message().contains(SECRET));
    }

    #[test]
    fn a_damaged_record_is_refused_and_not_taken_for_a_token() {
        for damaged in [
            "{",
            "{}",
            r#"{"version":2,"token":"t","hub":"https://hub.example","runner_id":"r"}"#,
            r#"{"version":1,"token":"t","runner_id":"r"}"#,
            r#"{"version":1,"token":"t","hub":"https://hub.example"}"#,
            r#"{"version":1,"token":" ","hub":"https://hub.example","runner_id":"r"}"#,
            r#"{"version":1,"token":"t","hub":"https://user@hub.example","runner_id":"r"}"#,
        ] {
            let error = PairedToken::read(damaged).expect_err(damaged);
            assert_eq!(error.code(), "pairing_record_invalid");
        }
    }

    #[test]
    fn debug_does_not_show_the_token() {
        assert!(!format!("{:?}", paired()).contains(SECRET));
    }
}
