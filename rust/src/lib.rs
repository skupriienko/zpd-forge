#![forbid(unsafe_code)]

//! Pure Safe Rust mathematical kernel for `zpd-forge`.
//! Zero external crates. Deterministic 1:1 parity with Python fallback.

/// Shannon binary entropy H(p) in bits, clamped to [0.0, 1.0].
pub fn binary_entropy(p: f64) -> f64 {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return 0.0;
    }
    let q = 1.0 - p;
    let h = -(p * p.log2() + q * q.log2());
    h.clamp(0.0, 1.0)
}

/// ZPD score: binary entropy weighted by whether `p` falls in `[low, high]`.
pub fn zpd_score(p: f64, low: f64, high: f64) -> (f64, bool, f64) {
    let h = binary_entropy(p);
    let in_zpd = p.is_finite() && p >= low && p <= high;
    let score = if in_zpd { h } else { h * 0.5 };
    (h, in_zpd, score)
}

/// Map N-dimensional coordinates into discrete lattice bin indices.
pub fn grid_cell(coords: &[f64], mins: &[f64], maxs: &[f64], bins: &[usize]) -> Option<Vec<usize>> {
    let n = coords.len();
    if n == 0 || mins.len() != n || maxs.len() != n || bins.len() != n {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let b = bins[i];
        if b == 0 || !coords[i].is_finite() || !mins[i].is_finite() || !maxs[i].is_finite() {
            return None;
        }
        let span = maxs[i] - mins[i];
        let norm = if span <= 0.0 {
            0.0
        } else {
            ((coords[i] - mins[i]) / span).clamp(0.0, 1.0)
        };
        let mut idx = (norm * (b as f64)).floor() as usize;
        if idx >= b {
            idx = b - 1;
        }
        out.push(idx);
    }
    Some(out)
}

/// Beta-Bernoulli Bayesian UCB / Gittins-index approximation.
pub fn beta_ucb_gittins(alpha: f64, beta: f64, total_trials: f64, c: f64) -> (f64, f64, f64) {
    let a = if alpha > 0.0 && alpha.is_finite() { alpha } else { 1.0 };
    let b = if beta > 0.0 && beta.is_finite() { beta } else { 1.0 };
    let sum = a + b;
    let mean = a / sum;
    let var = (a * b) / (sum * sum * (sum + 1.0));
    let std = var.max(0.0).sqrt();
    let t = total_trials.max(std::f64::consts::E);
    let index = mean + c * std * t.ln().sqrt();
    (mean, std, index)
}

fn extract_json_str<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{}\"", key);
    let pos = json.find(&pat)?;
    let after = &json[pos + pat.len()..];
    let colon = after.find(':')?;
    let rest = after[colon + 1..].trim_start();
    if !rest.starts_with('"') {
        return None;
    }
    let inner = &rest[1..];
    let end = inner.find('"')?;
    Some(&inner[..end])
}

fn extract_json_f64(json: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{}\"", key);
    let pos = json.find(&pat)?;
    let after = &json[pos + pat.len()..];
    let colon = after.find(':')?;
    let rest = after[colon + 1..].trim_start();
    let end = rest
        .find(|c: char| c == ',' || c == '}' || c.is_whitespace())
        .unwrap_or(rest.len());
    rest[..end].parse::<f64>().ok()
}

fn extract_json_f64_array(json: &str, key: &str) -> Option<Vec<f64>> {
    let pat = format!("\"{}\"", key);
    let pos = json.find(&pat)?;
    let after = &json[pos + pat.len()..];
    let colon = after.find(':')?;
    let rest = after[colon + 1..].trim_start();
    if !rest.starts_with('[') {
        return None;
    }
    let close = rest.find(']')?;
    let inner = rest[1..close].trim();
    if inner.is_empty() {
        return Some(Vec::new());
    }
    let mut vals = Vec::new();
    for part in inner.split(',') {
        let v = part.trim().parse::<f64>().ok()?;
        vals.push(v);
    }
    Some(vals)
}

/// Process a single JSON-over-stdio line and return a JSON response line.
pub fn handle_json_line(line: &str) -> String {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return String::from("{\"ok\":false,\"error\":\"empty request\"}");
    }
    let op = match extract_json_str(trimmed, "op") {
        Some(v) => v,
        None => return String::from("{\"ok\":false,\"error\":\"missing op\"}"),
    };
    match op {
        "ping" => String::from("{\"ok\":true,\"worker\":\"zpd-forge-worker\",\"version\":\"0.1.0\"}"),
        "entropy" => {
            let p = match extract_json_f64(trimmed, "p") {
                Some(v) => v,
                None => return String::from("{\"ok\":false,\"error\":\"missing p\"}"),
            };
            let low = extract_json_f64(trimmed, "low").unwrap_or(0.35);
            let high = extract_json_f64(trimmed, "high").unwrap_or(0.65);
            let (h, in_zpd, score) = zpd_score(p, low, high);
            format!(
                "{{\"ok\":true,\"entropy\":{:.12},\"in_zpd\":{},\"zpd_score\":{:.12}}}",
                h, in_zpd, score
            )
        }
        "gittins" => {
            let alpha = extract_json_f64(trimmed, "alpha").unwrap_or(1.0);
            let beta = extract_json_f64(trimmed, "beta").unwrap_or(1.0);
            let total_trials = extract_json_f64(trimmed, "total_trials").unwrap_or(2.0);
            let c = extract_json_f64(trimmed, "c").unwrap_or(1.4);
            let (mean, std, index) = beta_ucb_gittins(alpha, beta, total_trials, c);
            format!(
                "{{\"ok\":true,\"mean\":{:.12},\"std\":{:.12},\"index\":{:.12}}}",
                mean, std, index
            )
        }
        "cell" => {
            let coords = match extract_json_f64_array(trimmed, "coords") {
                Some(v) => v,
                None => return String::from("{\"ok\":false,\"error\":\"missing coords\"}"),
            };
            let mins = match extract_json_f64_array(trimmed, "mins") {
                Some(v) => v,
                None => return String::from("{\"ok\":false,\"error\":\"missing mins\"}"),
            };
            let maxs = match extract_json_f64_array(trimmed, "maxs") {
                Some(v) => v,
                None => return String::from("{\"ok\":false,\"error\":\"missing maxs\"}"),
            };
            let bins_f = match extract_json_f64_array(trimmed, "bins") {
                Some(v) => v,
                None => return String::from("{\"ok\":false,\"error\":\"missing bins\"}"),
            };
            let bins: Vec<usize> = bins_f.into_iter().map(|x| x.max(0.0) as usize).collect();
            match grid_cell(&coords, &mins, &maxs, &bins) {
                Some(cell) => {
                    let joined: Vec<String> = cell.into_iter().map(|v| v.to_string()).collect();
                    format!("{{\"ok\":true,\"cell\":[{}]}}", joined.join(","))
                }
                None => String::from("{\"ok\":false,\"error\":\"invalid cell arguments\"}"),
            }
        }
        _ => format!("{{\"ok\":false,\"error\":\"unknown op: {}\"}}", op),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_binary_entropy_bounds() {
        assert_eq!(binary_entropy(0.0), 0.0);
        assert_eq!(binary_entropy(1.0), 0.0);
        assert!((binary_entropy(0.5) - 1.0).abs() < 1e-12);
        assert!((binary_entropy(0.35) - binary_entropy(0.65)).abs() < 1e-12);
    }

    #[test]
    fn test_zpd_score_band() {
        let (h, in_zpd, score) = zpd_score(0.5, 0.35, 0.65);
        assert!(in_zpd);
        assert!((h - score).abs() < 1e-12);
        let (_, out_zpd, penalty_score) = zpd_score(0.9, 0.35, 0.65);
        assert!(!out_zpd);
        assert!(penalty_score < h);
    }

    #[test]
    fn test_grid_cell_mapping() {
        let cell = grid_cell(&[0.0, 0.5, 1.0], &[0.0, 0.0, 0.0], &[1.0, 1.0, 1.0], &[10, 10, 10])
            .expect("valid cell");
        assert_eq!(cell, vec![0, 5, 9]);
    }

    #[test]
    fn test_beta_ucb_gittins() {
        let (mean, std, idx) = beta_ucb_gittins(3.0, 2.0, 10.0, 1.4);
        assert!((mean - 0.6).abs() < 1e-12);
        assert!(std > 0.0);
        assert!(idx > mean);
    }

    #[test]
    fn test_json_ping_and_entropy() {
        let ping = handle_json_line("{\"op\":\"ping\"}");
        assert!(ping.contains("\"ok\":true"));
        assert!(ping.contains("zpd-forge-worker"));

        let ent = handle_json_line("{\"op\":\"entropy\",\"p\":0.5}");
        assert!(ent.contains("\"in_zpd\":true"));
        assert!(ent.contains("\"entropy\":1.000000000000"));
    }
}
