//! The token of the saved pairing goes to the Hub it was paired with and nowhere else.

use crate::{api_url_with_scheme, normalize_api_url, redact_worker_response, RunnerError};
use serde_json::Value;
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
fn hub_origin(api_url: &str) -> Option<(String, String, u16)> {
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
    Some((url.scheme().to_string(), host, url.port_or_known_default()?))
}

/// Whether two Hub URLs name the same origin. A URL without an origin equals nothing.
pub fn same_hub_origin(one: &str, other: &str) -> bool {
    hub_origin(one).is_some_and(|origin| hub_origin(other) == Some(origin))
}

/// The saved pairing's token together with the address of its Hub.
///
/// The text of the token can only be had for a destination, so whoever sends it
/// has asked whether it may go there.
#[derive(Clone, Eq, PartialEq)]
pub struct PairedToken {
    secret: String,
    hub: Option<String>,
}

impl PairedToken {
    /// None where the token is blank. A pairing without a Hub address keeps its
    /// token, and the token is then sent nowhere.
    pub fn new(secret: &str, paired_api_url: Option<&str>) -> Option<Self> {
        let filled = |text: &str| Some(text.trim().to_string()).filter(|text| !text.is_empty());
        Some(Self {
            secret: filled(secret)?,
            hub: paired_api_url.and_then(filled),
        })
    }

    /// The token, if `api_url` is the Hub that this machine was paired with.
    /// Pass the URL as it was given, not one that a parser has rewritten.
    pub fn for_hub(&self, api_url: &str) -> Result<&str, RunnerError> {
        let Some(hub) = self.hub.as_deref().filter(|hub| hub_origin(hub).is_some()) else {
            return Err(RunnerError::new(
                "pairing_hub_missing",
                "Saved pairing is missing its Hub address. Pair this Runner again.",
            ));
        };
        if !same_hub_origin(hub, api_url) {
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

impl fmt::Debug for PairedToken {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PairedToken")
            .field("secret", &"[redacted]")
            .field("hub", &self.hub)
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

    #[test]
    fn debug_does_not_show_the_token() {
        let token = PairedToken::new(SECRET, Some("https://hub.example")).expect("a token");
        assert!(!format!("{token:?}").contains(SECRET));
    }
}
