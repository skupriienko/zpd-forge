#![forbid(unsafe_code)]

use std::io::{self, BufRead, Write};
use zpd_forge_core::handle_json_line;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--health") {
        println!("{}", handle_json_line("{\"op\":\"ping\"}"));
        return;
    }

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    for line in stdin.lock().lines() {
        match line {
            Ok(raw) => {
                if raw.trim().is_empty() {
                    continue;
                }
                let resp = handle_json_line(&raw);
                let _ = writeln!(out, "{}", resp);
                let _ = out.flush();
            }
            Err(_) => break,
        }
    }
}
