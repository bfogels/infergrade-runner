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

/// The bare token that earlier versions kept. It does not say whose it is.
#[derive(Clone, Eq, PartialEq)]
pub struct OldToken(String);

impl fmt::Debug for OldToken {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("OldToken([redacted])")
    }
}

/// What a credential store holds.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StoredToken {
    Paired(PairedToken),
    Old(OldToken),
}

impl StoredToken {
    /// None for a blank text. A record that cannot be read is an error, never a guess.
    pub fn read(stored: &str) -> Result<Option<Self>, RunnerError> {
        let stored = stored.trim();
        if !stored.starts_with('{') {
            let old = || Self::Old(OldToken(stored.to_string()));
            return Ok((!stored.is_empty()).then(old));
        }
        serde_json::from_str::<Value>(stored)
            .ok()
            .filter(|record| record["version"] == RECORD_VERSION)
            .and_then(|record| {
                let field = |name: &str| record[name].as_str().unwrap_or_default();
                PairedToken::new(field("token"), field("hub"), field("runner_id")).ok()
            })
            .map(|token| Some(Self::Paired(token)))
            .ok_or_else(|| {
                RunnerError::new(
                    "pairing_record_invalid",
                    "Saved pairing cannot be read. Pair this Runner again.",
                )
            })
    }

    /// Whose token this is. A record says so itself, whatever the profile says.
    ///
    /// An old item does not, and the profile beside it is no proof, because other
    /// programs write that file. Asking a Hub would hand it the token. So an old
    /// item is adopted only for the official Hub, which is no stranger. Its runner
    /// is the one in the profile, unless the profile holds another token: then
    /// the command line saved it and names its own runner. No Hub endpoint tells
    /// which runner a token was issued for.
    fn owner(self, profile: Option<&Value>) -> Result<PairedToken, RunnerError> {
        let secret = match self {
            Self::Paired(token) => return Ok(token),
            Self::Old(OldToken(secret)) => secret,
        };
        if !profile_string(profile, "api_url")
            .is_some_and(|address| same_hub_origin(OFFICIAL_HUB_URL, &address))
        {
            return Err(RunnerError::new(
                "pairing_origin_unknown",
                "An earlier version saved this connection without its Hub. Pair this Runner again.",
            ));
        }
        profile_string(profile, "runner_id")
            .filter(|_| {
                profile_string(profile, "access_token").is_none_or(|other| other == secret)
            })
            .and_then(|runner_id| PairedToken::new(&secret, OFFICIAL_HUB_URL, &runner_id).ok())
            .ok_or_else(|| {
                RunnerError::new(
                    "pairing_runner_unknown",
                    "An earlier version saved this connection, and another one was saved over part of it. Pair this Runner again.",
                )
            })
    }
}

/// The saved pairing, for a command that uses it. An old item that is adopted is
/// stored as a record, once.
pub fn load_paired_token<T: TokenStore>(
    profile: Option<&Value>,
    tokens: &T,
) -> Result<Option<PairedToken>, RunnerError> {
    let Some(stored) = tokens.load_runner_token()? else {
        return Ok(None);
    };
    let old = matches!(stored, StoredToken::Old(_));
    let token = stored.owner(profile)?;
    if old {
        tokens.save_runner_token(&token)?;
    }
    Ok(Some(token))
}

/// The saved pairing, for a command that only shows it. It writes nothing.
pub fn read_paired_token<T: TokenStore>(
    profile: Option<&Value>,
    tokens: &T,
) -> Result<Option<PairedToken>, RunnerError> {
    let stored = tokens.load_runner_token()?;
    stored.map(|stored| stored.owner(profile)).transpose()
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
            *self.0.lock().unwrap() = Some(token.to_stored());
            Ok(())
        }
        fn load_runner_token(&self) -> Result<Option<StoredToken>, RunnerError> {
            StoredToken::read(&self.0.lock().unwrap().clone().unwrap_or_default())
        }
        fn clear_runner_token(&self) -> Result<bool, RunnerError> {
            Ok(self.0.lock().unwrap().take().is_some())
        }
    }

    fn load(store: &StoredText, profile: Value) -> Result<Option<PairedToken>, String> {
        load_paired_token(Some(&profile), store).map_err(|error| error.code().to_string())
    }

    #[test]
    fn a_record_says_whose_token_it_is_whatever_the_profile_says() {
        let store = StoredText::holding(&paired().to_stored());
        let before = store.text();
        for profile in [
            json!({"api_url": HUB, "runner_id": "runner_a"}),
            json!({"api_url": HUB, "runner_id": "runner_b", "access_token": "another"}),
            json!({"api_url": "https://b.example", "runner_id": "runner_b"}),
            json!({}),
        ] {
            assert_eq!(load(&store, profile), Ok(Some(paired())));
        }
        assert_eq!(load_paired_token(None, &store), Ok(Some(paired())));
        assert_eq!(store.text(), before);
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
    fn an_old_item_is_adopted_once_for_the_official_hub() {
        for profile in [
            json!({"api_url": OFFICIAL_HUB_URL, "runner_id": "runner_a"}),
            json!({"api_url": "https://API.infergrade.com:443/", "runner_id": "runner_a", "access_token": SECRET}),
        ] {
            let store = StoredText::holding(SECRET);
            let shown = read_paired_token(Some(&profile), &store).unwrap();
            assert_eq!(store.text(), SECRET, "a look writes nothing");
            let token = load(&store, profile).unwrap().expect("a token");
            assert_eq!(shown.as_ref(), Some(&token));
            assert_eq!(token.for_hub(OFFICIAL_HUB_URL), Ok(SECRET));
            assert!(token.for_hub(HUB).is_err());
            assert_eq!(token.runner_id(), "runner_a");
            assert_eq!(store.text(), token.to_stored());
            let other = json!({"api_url": HUB, "runner_id": "runner_b"});
            assert_eq!(load(&store, other), Ok(Some(token)));
        }
    }

    #[test]
    fn an_old_item_is_not_adopted_on_a_guess() {
        for (profile, code) in [
            (json!({"api_url": HUB}), "pairing_origin_unknown"),
            // The same token beside the address proves nothing either.
            (
                json!({"api_url": HUB, "runner_id": "runner_a", "access_token": SECRET}),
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
            (json!({"api_url": " "}), "pairing_origin_unknown"),
            (json!({}), "pairing_origin_unknown"),
            // The runner here is the command line's, and is not copied.
            (
                json!({"api_url": OFFICIAL_HUB_URL, "runner_id": "runner_b", "access_token": "another"}),
                "pairing_runner_unknown",
            ),
            (
                json!({"api_url": OFFICIAL_HUB_URL}),
                "pairing_runner_unknown",
            ),
        ] {
            let store = StoredText::holding(SECRET);
            assert_eq!(load(&store, profile), Err(code.to_string()));
            assert_eq!(store.text(), SECRET);
        }
    }

    #[test]
    fn a_damaged_record_is_refused_and_not_taken_for_a_token() {
        assert_eq!(StoredToken::read("  "), Ok(None));
        for damaged in [
            "{",
            "{}",
            r#"{"version":2,"token":"t","hub":"https://hub.example","runner_id":"r"}"#,
            r#"{"version":1,"token":"t","runner_id":"r"}"#,
            r#"{"version":1,"token":"t","hub":"https://hub.example"}"#,
            r#"{"version":1,"token":" ","hub":"https://hub.example","runner_id":"r"}"#,
            r#"{"version":1,"token":"t","hub":"https://user@hub.example","runner_id":"r"}"#,
        ] {
            let error = StoredToken::read(damaged).expect_err(damaged);
            assert_eq!(error.code(), "pairing_record_invalid");
        }
    }

    #[test]
    fn debug_does_not_show_the_token() {
        let old = StoredToken::read(SECRET).unwrap();
        assert!(!format!("{:?} {old:?}", paired()).contains(SECRET));
    }
}
