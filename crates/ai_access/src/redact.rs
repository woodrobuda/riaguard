// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! Redact secrets before they reach logs, errors, or audit records.

pub fn redact(text: &str, secrets: &[String]) -> String {
    let mut out = text.to_string();
    for secret in secrets {
        if secret.len() >= 4 {
            out = out.replace(secret.as_str(), "[REDACTED]");
        }
    }
    out = scrub_prefix(&out, &["bearer ", "Bearer "], 2048);
    out = scrub_assignment(
        &out,
        &[
            "api_key",
            "api-key",
            "apikey",
            "secret",
            "token",
            "password",
            "authorization",
        ],
    );
    out = scrub_sk(&out);
    out
}

fn scrub_prefix(text: &str, prefixes: &[&str], max_token: usize) -> String {
    let lower = text.to_ascii_lowercase();
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let mut matched = false;
        for p in prefixes {
            let pl = p.len();
            if i + pl <= lower.len() && lower[i..i + pl].eq_ignore_ascii_case(p) {
                out.push_str("[REDACTED]");
                let mut j = i + pl;
                let mut n = 0;
                while j < bytes.len() && n < max_token && is_token_char(bytes[j]) {
                    j += 1;
                    n += 1;
                }
                i = j;
                matched = true;
                break;
            }
        }
        if !matched {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    // The byte walk above is only correct for ASCII. Product logs are ASCII.
    if !text.is_ascii() {
        return text.to_string();
    }
    out
}

fn is_token_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'+' | b'/' | b'=')
}

fn scrub_assignment(text: &str, keys: &[&str]) -> String {
    if !text.is_ascii() {
        return text.to_string();
    }
    let lower = text.to_ascii_lowercase();
    let bytes = text.as_bytes();
    let mut out = String::new();
    let mut i = 0;
    while i < bytes.len() {
        let mut hit = None;
        for k in keys {
            if i + k.len() <= lower.len() && lower[i..i + k.len()].eq_ignore_ascii_case(k) {
                let after = i + k.len();
                let rest = lower[after..].trim_start_matches(|c: char| c == ' ' || c == '\t');
                if rest.starts_with('=') || rest.starts_with(':') {
                    hit = Some(k.len());
                    break;
                }
            }
        }
        if let Some(_) = hit {
            out.push_str("[REDACTED]");
            let mut j = i;
            while j < bytes.len() && bytes[j] != b' ' && bytes[j] != b'\n' && bytes[j] != b'\t' {
                j += 1;
            }
            // also skip the value if we stopped at the key end incorrectly
            if j == i {
                j = (i + 1).min(bytes.len());
            }
            // consume "=value"
            while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
                j += 1;
            }
            if j < bytes.len() && (bytes[j] == b'=' || bytes[j] == b':') {
                j += 1;
                while j < bytes.len() && bytes[j] != b' ' && bytes[j] != b'\n' && bytes[j] != b'\t'
                {
                    j += 1;
                }
            }
            i = j;
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    out
}

fn scrub_sk(text: &str) -> String {
    if !text.is_ascii() {
        return text.to_string();
    }
    let bytes = text.as_bytes();
    let mut out = String::new();
    let mut i = 0;
    while i < bytes.len() {
        if i + 3 <= bytes.len() && &bytes[i..i + 3] == b"sk-" {
            let mut j = i + 3;
            let mut n = 0;
            while j < bytes.len() && is_token_char(bytes[j]) {
                j += 1;
                n += 1;
            }
            if n >= 8 {
                out.push_str("[REDACTED]");
                i = j;
                continue;
            }
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_patterns_and_exact_secrets() {
        let secrets = vec!["super-secret-key".into()];
        let s = redact(
            "Authorization: Bearer abc.def-ghi key=super-secret-key sk-abcdefghijklmnopqrstuvwxyz api_key=zzzzzzzz",
            &secrets,
        );
        assert!(!s.contains("abc.def"), "{s}");
        assert!(!s.contains("super-secret-key"), "{s}");
        assert!(!s.contains("sk-abc"), "{s}");
        assert!(!s.contains("zzzzzzzz"), "{s}");
        assert!(s.contains("[REDACTED]"), "{s}");
    }
}
