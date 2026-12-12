// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

use std::io::{self, Read, Write};
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let mut input: Option<String> = None;
    while let Some(a) = args.next() {
        if a == "--input" || a == "-i" {
            input = args.next();
        } else if a == "--help" || a == "-h" {
            eprintln!(
                "riaguard JSON CLI. Analysis only; never places orders. Not investment advice."
            );
            eprintln!("Usage: riaguard [--input request.json]");
            return ExitCode::SUCCESS;
        }
    }
    let raw = if let Some(path) = input {
        match std::fs::read_to_string(&path) {
            Ok(s) => s,
            Err(e) => {
                let body = riaguard_cli::dispatch(&serde_json::json!({"op": null}));
                let _ = body;
                eprintln!("{e}");
                return ExitCode::from(2);
            }
        }
    } else {
        let mut s = String::new();
        if io::stdin().read_to_string(&mut s).is_err() {
            return ExitCode::from(2);
        }
        s
    };
    if raw.trim().is_empty() {
        let body = serde_json::json!({
            "contract": "riaguard.cli.v1", "ok": false, "op": null, "engine": "rust",
            "version": riaguard::VERSION, "error": {"type": "bad_request", "message": "empty request"}
        });
        println!("{body}");
        return ExitCode::from(2);
    }
    let req: serde_json::Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(e) => {
            let body = serde_json::json!({
                "contract": "riaguard.cli.v1", "ok": false, "op": null, "engine": "rust",
                "version": riaguard::VERSION, "error": {"type": "bad_request", "message": e.to_string()}
            });
            println!("{body}");
            return ExitCode::from(2);
        }
    };
    let (body, code) = riaguard_cli::dispatch(&req);
    let _ = writeln!(io::stdout(), "{body}");
    ExitCode::from(code)
}
