//! Fetch a file that is pinned by its SHA-256, and wait patiently for a host that is busy.
//!
//! The content of such a file never changes, so a host that answers "too many requests" is a reason
//! to wait and not a reason to fail. What is accepted does not depend on the number of tries: size
//! and digest are checked once, after the last byte, and a file that differs is refused and not
//! fetched again.
//!
//! A request made here has no place for a token. Its only input is an address, and one with a login
//! in it is refused, because the HTTP client would turn that into an `Authorization` header.

use std::error::Error;
use std::hash::{BuildHasher, Hasher};
use std::io::{self, Read, Write};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use url::Url;

/// Seconds between the five tries, a minute in all. Longer where the server asks for it.
const PAUSES: &[u64] = &[4, 8, 16, 32];
/// A server that asks for a longer wait is left alone: never ask again sooner than it said.
const LONGEST_RETRY_AFTER: Duration = Duration::from_secs(60);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
/// For the answer to begin, and then for each part of it to arrive. Not for the whole file.
const SILENCE_TIMEOUT: Duration = Duration::from_secs(60);

/// What makes a file the pinned one.
pub(crate) struct Pin<'a> {
    pub(crate) sha256: &'a str,
    pub(crate) size_bytes: Option<u64>,
}

impl Pin<'_> {
    /// Refuse bytes that are not the pinned file.
    pub(crate) fn check(&self, name: &str, bytes: &[u8]) -> Result<(), String> {
        if let Some(expected) = self.size_bytes.filter(|size| *size != bytes.len() as u64) {
            return Err(format!(
                "{name} length mismatch: expected {expected}, got {}",
                bytes.len()
            ));
        }
        let actual = crate::sha256_hex(bytes);
        if actual != self.sha256 {
            return Err(format!(
                "{name} checksum mismatch: expected {}, got {actual}",
                self.sha256
            ));
        }
        Ok(())
    }
}

/// How the tries are spaced. The tests put stand-ins here.
struct Patience<'a> {
    pauses: &'a [u64],
    /// Something between nothing and the given time, added to a pause.
    jitter: &'a dyn Fn(Duration) -> Duration,
    sleep: &'a dyn Fn(Duration),
    say: &'a dyn Fn(&str),
    /// Only a test's stand-in server is asked without TLS.
    allow_http: bool,
}

/// The file at `url`, held to its pin and to at most `most` bytes. `name` is what messages call it.
pub(crate) fn fetch(url: &str, name: &str, pin: &Pin, most: u64) -> Result<Vec<u8>, String> {
    let patience = Patience {
        pauses: PAUSES,
        jitter: &random_part,
        sleep: &std::thread::sleep,
        say: &|line| {
            // Beside the receipt on stdout. A desktop app may have no stderr, and that is no failure.
            let _ = writeln!(io::stderr(), "info: {line}");
        },
        allow_http: false,
    };
    fetch_with(url, name, pin, most, &patience)
}

struct Failure {
    message: String,
    short: String,
    /// The wait that the server asked for. None: the same question would have the same answer.
    wait: Option<Duration>,
}

impl Failure {
    fn last(message: String) -> Self {
        Self {
            short: message.clone(),
            message,
            wait: None,
        }
    }

    fn passing(message: String, short: &str) -> Self {
        Self {
            message,
            short: short.to_string(),
            wait: Some(Duration::ZERO),
        }
    }
}

fn fetch_with(
    url: &str,
    name: &str,
    pin: &Pin,
    most: u64,
    patience: &Patience,
) -> Result<Vec<u8>, String> {
    let url = Url::parse(url).map_err(|_| format!("{name} has no valid download address"))?;
    let allow_http = patience.allow_http;
    if !may_ask(&url, allow_http) {
        return Err(format!("{name} must use HTTPS, without a login"));
    }
    let client = reqwest::blocking::Client::builder()
        .connect_timeout(CONNECT_TIMEOUT)
        .timeout(SILENCE_TIMEOUT)
        .redirect(reqwest::redirect::Policy::custom(move |attempt| {
            if !may_ask(attempt.url(), allow_http) {
                attempt.error("a download may only be redirected to HTTPS, without a login")
            } else if attempt.previous().len() > 10 {
                attempt.error("too many redirects")
            } else {
                attempt.follow()
            }
        }))
        .build()
        .map_err(|error| format!("could not initialize runtime downloader: {error}"))?;
    let most = pin.size_bytes.unwrap_or(most).min(most);
    let mut tries = 0;
    let bytes = loop {
        let failure = match fetch_once(&client, &url, name, most) {
            Ok(bytes) => break bytes,
            Err(failure) => failure,
        };
        let pause = patience.pauses.get(tries).copied().map(Duration::from_secs);
        tries += 1;
        let (Some(asked), Some(pause)) = (failure.wait, pause) else {
            return Err(match tries {
                1 => failure.message,
                _ => format!("{} (tried {tries} times)", failure.message),
            });
        };
        let wait = pause.max(asked) + (patience.jitter)(pause / 4);
        (patience.say)(&format!(
            "{name}: {}; trying again in {} s",
            failure.short,
            wait.as_secs_f64().ceil()
        ));
        (patience.sleep)(wait);
    };
    // Once, and outside the tries: another file is not made the right one by asking again.
    pin.check(name, &bytes)?;
    Ok(bytes)
}

fn may_ask(url: &Url, allow_http: bool) -> bool {
    (url.scheme() == "https" || allow_http) && url.username().is_empty() && url.password().is_none()
}

fn fetch_once(
    client: &reqwest::blocking::Client,
    url: &Url,
    name: &str,
    most: u64,
) -> Result<Vec<u8>, Failure> {
    let mut response = client.get(url.clone()).send().map_err(|error| {
        let message = format!("could not download {name}: {error}");
        if may_pass(&error) {
            Failure::passing(message, "the connection failed")
        } else {
            Failure::last(message)
        }
    })?;
    let status = response.status();
    if !status.is_success() {
        let retry_after = response.headers().get(reqwest::header::RETRY_AFTER);
        return Err(Failure {
            message: format!("{name} download failed with HTTP {status}"),
            short: format!("the server answered HTTP {status}"),
            wait: match status.as_u16() {
                408 | 425 | 429 | 500 | 502..=504 | 506..=599 => match retry_after {
                    None => Some(Duration::ZERO),
                    Some(said) => said
                        .to_str()
                        .ok()
                        .and_then(|said| asked_wait(said, SystemTime::now()))
                        .filter(|asked| *asked <= LONGEST_RETRY_AFTER),
                },
                _ => None,
            },
        });
    }
    let too_large = || Failure::last(format!("{name} is larger than the {most} bytes allowed"));
    if response.content_length().is_some_and(|size| size > most) {
        return Err(too_large());
    }
    let mut bytes = Vec::new();
    // One byte more than may come, to notice it. The client reports a body that ends before its
    // announced length as an error, and it decodes nothing, so every error here is the connection's.
    response
        .by_ref()
        .take(most.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|error| {
            Failure::passing(
                format!("could not read {name}: the connection broke: {error}"),
                "the connection broke",
            )
        })?;
    if bytes.len() as u64 > most {
        return Err(too_large());
    }
    Ok(bytes)
}

/// Whether a request that got no answer can get one in a minute: a time-out, a connection that broke,
/// or a name server that was busy. Not a refused connection, an unknown name or a bad certificate.
fn may_pass(error: &reqwest::Error) -> bool {
    if error.is_builder() || error.is_redirect() {
        return false;
    }
    if error.is_timeout() {
        return true;
    }
    let mut source = error.source();
    while let Some(cause) = source {
        if let Some(cause) = cause.downcast_ref::<io::Error>() {
            use io::ErrorKind::{
                BrokenPipe, ConnectionAborted, ConnectionReset, TimedOut, UnexpectedEof,
            };
            if matches!(
                cause.kind(),
                BrokenPipe | ConnectionAborted | ConnectionReset | TimedOut | UnexpectedEof
            ) {
                return true;
            }
            // The standard library has no kind for a name server that says "try again".
            if cause
                .to_string()
                .contains("Temporary failure in name resolution")
                || (cfg!(windows) && cause.raw_os_error() == Some(11002))
            {
                return true;
            }
        }
        source = cause.source();
    }
    // Connected, and closed before any answer.
    error.is_request() && !error.is_connect()
}

/// The time for which a server asked to be left alone in `Retry-After`: seconds, or a date as HTTP
/// writes it. None if it cannot be read.
fn asked_wait(said: &str, now: SystemTime) -> Option<Duration> {
    let said = said.trim();
    if !said.is_empty() && said.len() <= 9 && said.bytes().all(|byte| byte.is_ascii_digit()) {
        return said.parse().ok().map(Duration::from_secs);
    }
    let until = UNIX_EPOCH + Duration::from_secs(http_date(said)?);
    Some(until.duration_since(now).unwrap_or(Duration::ZERO))
}

/// Seconds since 1970 of `Tue, 14 Nov 2023 22:13:20 GMT`, the one form that a server may write today.
fn http_date(said: &str) -> Option<u64> {
    let (_, rest) = said.split_once(", ")?;
    let parts: Vec<&str> = rest.split(' ').collect();
    let [day, month, year, clock, "GMT"] = parts[..] else {
        return None;
    };
    let months = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let month = months.iter().position(|name| *name == month)? as u64;
    let (day, year): (u64, u64) = (day.parse().ok()?, year.parse().ok()?);
    let clock = clock
        .split(':')
        .map(|part| part.parse().ok())
        .collect::<Option<Vec<u64>>>()?;
    let [hour, minute, second] = clock[..] else {
        return None;
    };
    if !(1970..=9999).contains(&year)
        || !(1..=31).contains(&day)
        || hour > 23
        || minute > 59
        || second > 60
    {
        return None;
    }
    // Counted from March, so that a leap day is the last of its year.
    let (shifted_year, shifted_month) = if month < 2 {
        (year - 1, month + 10)
    } else {
        (year, month - 2)
    };
    let days = shifted_year * 365 + shifted_year / 4 - shifted_year / 100
        + shifted_year / 400
        + (shifted_month * 153 + 2) / 5
        + day
        - 1
        - 719_468;
    Some(days * 86_400 + hour * 3_600 + minute * 60 + second)
}

/// So that machines which were refused together do not come back together. The standard library
/// seeds each new hasher at random, which is enough for that.
fn random_part(most: Duration) -> Duration {
    let number = std::collections::hash_map::RandomState::new()
        .build_hasher()
        .finish();
    most.mul_f64(number as f64 / u64::MAX as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::io::{BufRead, BufReader};
    use std::net::{TcpListener, TcpStream};
    use std::sync::{Arc, Mutex};

    const DATA: &[u8] = b"the pinned file";
    const NAME: &str = "managed runtime archive";

    enum Answer {
        Status(u16, &'static str),
        File(&'static [u8]),
        /// Announces the whole file and closes after a part of it.
        Short,
        /// Closes with the request unread, which resets the connection.
        Reset,
        /// Reads the request and closes without a word.
        Silent,
    }
    use Answer::{File, Reset, Short, Silent, Status};

    fn reply(mut stream: TcpStream, answer: &Answer, asked: &Mutex<Vec<String>>) {
        let mut request = String::new();
        if matches!(answer, Reset) {
            stream.read_exact(&mut [0]).unwrap();
        } else {
            let mut lines = BufReader::new(stream.try_clone().unwrap());
            while lines.read_line(&mut request).unwrap() > 2 {}
        }
        asked.lock().unwrap().push(request);
        let mut write = |head: String, body: &[u8]| {
            let _ = stream
                .write_all(format!("HTTP/1.1 {head}\r\nConnection: close\r\n\r\n").as_bytes());
            let _ = stream.write_all(body);
        };
        match answer {
            Status(code, headers) => write(format!("{code} X\r\nContent-Length: 0{headers}"), b""),
            File(body) => write(format!("200 OK\r\nContent-Length: {}", body.len()), body),
            Short => write(
                format!("200 OK\r\nContent-Length: {}", DATA.len()),
                &DATA[..4],
            ),
            Reset | Silent => {}
        }
    }

    struct Outcome {
        result: Result<Vec<u8>, String>,
        requests: Vec<String>,
        waits: Vec<u64>,
        said: Vec<String>,
    }

    /// Fetch from a stand-in that gives these answers in turn, and the last one again and again.
    fn ask(answers: Vec<Answer>) -> Outcome {
        ask_for(answers, Some(DATA.len() as u64), 1000)
    }

    fn ask_for(answers: Vec<Answer>, size_bytes: Option<u64>, most: u64) -> Outcome {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/file", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let heard = requests.clone();
        std::thread::spawn(move || {
            for (number, stream) in listener.incoming().enumerate() {
                let answer = &answers[number.min(answers.len() - 1)];
                reply(stream.unwrap(), answer, &heard);
            }
        });
        let (waits, said) = (RefCell::new(Vec::new()), RefCell::new(Vec::new()));
        let result = fetch_with(
            &url,
            NAME,
            &Pin {
                sha256: &crate::sha256_hex(DATA),
                size_bytes,
            },
            most,
            &Patience {
                pauses: PAUSES,
                jitter: &|_| Duration::ZERO,
                sleep: &|wait| waits.borrow_mut().push(wait.as_secs()),
                say: &|line| said.borrow_mut().push(line.to_string()),
                allow_http: true,
            },
        );
        let requests = requests.lock().unwrap().clone();
        Outcome {
            result,
            requests,
            waits: waits.into_inner(),
            said: said.into_inner(),
        }
    }

    #[test]
    fn a_busy_host_is_asked_again_and_the_wait_that_it_names_is_kept() {
        for (answers, waits) in [
            (vec![File(DATA)], vec![]),
            (vec![Status(429, ""), File(DATA)], vec![4]),
            (vec![Status(429, "\r\nRetry-After: 9"), File(DATA)], vec![9]),
            (vec![Status(429, "\r\nRetry-After: 1"), File(DATA)], vec![4]),
            (
                vec![Status(429, "\r\nRetry-After: 60"), File(DATA)],
                vec![60],
            ),
            (vec![Status(500, ""), File(DATA)], vec![4]),
            (
                vec![
                    Status(408, ""),
                    Status(425, ""),
                    Status(503, ""),
                    File(DATA),
                ],
                vec![4, 8, 16],
            ),
            (vec![Reset, File(DATA)], vec![4]),
            (vec![Silent, File(DATA)], vec![4]),
            (vec![Short, File(DATA)], vec![4]),
        ] {
            let outcome = ask(answers);
            assert_eq!(outcome.result.as_deref(), Ok(DATA));
            assert_eq!(outcome.waits, waits);
            assert_eq!(outcome.requests.len(), waits.len() + 1);
            assert_eq!(outcome.said.len(), waits.len());
        }
    }

    #[test]
    fn a_person_is_told_what_is_waited_for() {
        let outcome = ask(vec![Status(429, "\r\nRetry-After: 9"), Short, File(DATA)]);
        assert_eq!(
            outcome.said,
            [
                "managed runtime archive: the server answered HTTP 429 Too Many Requests; trying again in 9 s",
                "managed runtime archive: the connection broke; trying again in 8 s"
            ]
        );
    }

    #[test]
    fn what_stays_so_is_asked_once() {
        for (code, headers) in [
            (400, ""),
            (401, ""),
            (403, ""),
            (404, ""),
            (404, "\r\nRetry-After: 1"),
            (410, ""),
            (501, ""),
            (505, ""),
            (429, "\r\nRetry-After: 61"),
            (429, "\r\nRetry-After: soon"),
        ] {
            let outcome = ask(vec![Status(code, headers), File(DATA)]);
            let error = outcome.result.unwrap_err();
            assert!(
                error.starts_with(&format!("{NAME} download failed with HTTP {code}")),
                "{error}"
            );
            assert!(!error.contains("tried"), "{error}");
            assert_eq!((outcome.requests.len(), outcome.waits.len()), (1, 0));
        }
    }

    #[test]
    fn the_tries_are_bounded() {
        for answer in [Status(503, ""), Short] {
            let outcome = ask(vec![answer]);
            assert!(outcome.result.unwrap_err().ends_with("(tried 5 times)"));
            assert_eq!(outcome.requests.len(), 5);
            assert_eq!(outcome.waits, [4, 8, 16, 32]);
        }
    }

    #[test]
    fn another_file_is_refused_once_and_never_taken() {
        for (body, words) in [
            (&b"the pinned filE"[..], "checksum mismatch"),
            (&b"the pinned"[..], "length mismatch: expected 15, got 10"),
            (&b"the pinned file and more"[..], "larger than the 15 bytes"),
        ] {
            let outcome = ask(vec![File(body), File(DATA)]);
            let error = outcome.result.unwrap_err();
            assert!(error.contains(words), "{error}");
            assert_eq!((outcome.requests.len(), outcome.waits.len()), (1, 0));
        }
        // A busy host first and then a wrong file: one more try, and the refusal stands.
        let outcome = ask(vec![Status(503, ""), File(b"the pinned filE"), File(DATA)]);
        assert!(outcome.result.unwrap_err().contains("checksum mismatch"));
        assert_eq!(outcome.requests.len(), 2);
        // Without a pinned size the general cap holds.
        let outcome = ask_for(vec![File(DATA)], None, 14);
        assert!(outcome.result.unwrap_err().contains("larger than the 14"));
        assert_eq!(ask_for(vec![File(DATA)], None, 15).result.unwrap(), DATA);
    }

    #[test]
    fn a_download_sends_no_credential() {
        let outcome = ask(vec![Status(503, ""), File(DATA)]);
        for request in outcome.requests {
            let request = request.to_ascii_lowercase();
            assert!(request.starts_with("get /file http/1.1"), "{request}");
            for word in ["authorization", "cookie", "bearer", "token"] {
                assert!(!request.contains(word), "{request}");
            }
        }
    }

    #[test]
    fn only_https_without_a_login_is_asked_also_after_a_redirect() {
        let pin = Pin {
            sha256: "",
            size_bytes: None,
        };
        for url in [
            "http://127.0.0.1:9/file",
            "https://user:word@127.0.0.1:9/file",
            "https://user@127.0.0.1:9/file",
            "file:///etc/hosts",
        ] {
            let error = fetch(url, NAME, &pin, 1).unwrap_err();
            assert!(error.contains("must use HTTPS, without a login"), "{error}");
        }
        for (url, allowed) in [
            ("https://example.test/file", true),
            ("http://example.test/file", false),
            ("https://user@example.test/file", false),
        ] {
            assert_eq!(may_ask(&Url::parse(url).unwrap(), false), allowed);
        }
        // The client itself refuses such a redirect, and does not ask again.
        let outcome = ask(vec![
            Status(302, "\r\nLocation: http://user:word@127.0.0.1:9/file"),
            File(DATA),
        ]);
        assert!(outcome.result.unwrap_err().contains("redirect"));
        assert_eq!((outcome.requests.len(), outcome.waits.len()), (1, 0));
    }

    #[test]
    fn a_wait_can_be_a_date() {
        let now = UNIX_EPOCH + Duration::from_secs(1_700_000_000); // 14 November 2023, 22:13:20 GMT
        for (said, seconds) in [
            ("7", Some(7)),
            ("0", Some(0)),
            ("Tue, 14 Nov 2023 22:13:32 GMT", Some(12)),
            ("Tue, 14 Nov 2023 22:13:00 GMT", Some(0)),
            ("Thu, 29 Feb 2024 00:00:00 GMT", Some(9_164_800)),
            ("Tue, 14 Nov 2023 22:13:32 +0000", None),
            ("Tue, 14 Foo 2023 22:13:32 GMT", None),
            ("Tue, 99 Nov 2023 22:13:32 GMT", None),
            ("-1", None),
            ("1e9", None),
            ("soon", None),
            ("", None),
        ] {
            assert_eq!(
                asked_wait(said, now),
                seconds.map(Duration::from_secs),
                "{said}"
            );
        }
    }

    #[test]
    fn the_added_time_stays_within_its_bound_and_varies() {
        let most = Duration::from_secs(1);
        let parts: Vec<Duration> = (0..50).map(|_| random_part(most)).collect();
        assert!(parts.iter().all(|part| *part <= most));
        assert!(parts.iter().any(|part| *part != parts[0]));
    }
}
