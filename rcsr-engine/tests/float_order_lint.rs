//! Guard against comparators that are not total orders (#1481).
//!
//! `a.partial_cmp(b).unwrap_or(Ordering::Equal)` calls a NaN equal to every
//! value, so "equal" is not transitive and the sort order of a slice with a NaN
//! depends on the input order. The same holds for `Less` and `Greater`.
//!
//! The lint reports every `partial_cmp` call in `src/` and `tests/` whose method
//! chain reaches `unwrap_or(..)` with an `Ordering` variant. `.unwrap()`,
//! `.expect(..)` and `Some(..)` uses are not reported: they panic or pass the
//! `Option` on.
//!
//! `tests/float-order-allow.txt` lists the remaining uses as `<path>:<fn> <reason>`.
//! The reason starts with `finite by construction:`, `search path, pinned by #1431`,
//! `follow-up #<n>` or `test code`. A hit without an entry fails, and so does an entry without a hit.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

const REASONS: [&str; 4] = ["finite by construction:", "search path, pinned by #1431", "follow-up #", "test code"];

#[derive(Debug, PartialEq, Eq)]
struct Hit {
    line: usize,
    func: String,
}

/// Replaces comments, string literals and char literals with spaces. Newlines
/// stay, so line numbers survive.
fn strip(src: &str) -> Vec<char> {
    let c: Vec<char> = src.chars().collect();
    let mut out = c.clone();
    let blank = |out: &mut Vec<char>, from: usize, to: usize| {
        for ch in &mut out[from..to] {
            if *ch != '\n' {
                *ch = ' ';
            }
        }
    };
    let mut i = 0;
    while i < c.len() {
        let rest = &c[i..];
        if rest.starts_with(&['/', '/']) {
            let mut j = i;
            while j < c.len() && c[j] != '\n' {
                j += 1;
            }
            blank(&mut out, i, j);
            i = j;
        } else if rest.starts_with(&['/', '*']) {
            let (mut j, mut depth) = (i + 2, 1);
            while j < c.len() && depth > 0 {
                if c[j..].starts_with(&['/', '*']) {
                    depth += 1;
                    j += 2;
                } else if c[j..].starts_with(&['*', '/']) {
                    depth -= 1;
                    j += 2;
                } else {
                    j += 1;
                }
            }
            blank(&mut out, i, j);
            i = j;
        } else if c[i] == 'r' && raw_open(&c, i).is_some() {
            let (hashes, start) = raw_open(&c, i).unwrap();
            let close: Vec<char> = std::iter::once('"').chain(std::iter::repeat_n('#', hashes)).collect();
            let mut j = start;
            while j < c.len() && !c[j..].starts_with(&close) {
                j += 1;
            }
            let end = (j + close.len()).min(c.len());
            blank(&mut out, i, end);
            i = end;
        } else if c[i] == '"' {
            let mut j = i + 1;
            while j < c.len() && c[j] != '"' {
                j += if c[j] == '\\' { 2 } else { 1 };
            }
            let end = (j + 1).min(c.len());
            blank(&mut out, i, end);
            i = end;
        } else if c[i] == '\'' {
            let end = if c.get(i + 1) == Some(&'\\') {
                let mut j = i + 2;
                while j < c.len() && c[j] != '\'' {
                    j += 1;
                }
                Some(j + 1)
            } else if c.get(i + 2) == Some(&'\'') {
                Some(i + 3)
            } else {
                None
            };
            match end {
                Some(end) => {
                    let end = end.min(c.len());
                    blank(&mut out, i, end);
                    i = end;
                }
                None => i += 1,
            }
        } else {
            i += 1;
        }
    }
    out
}

/// At `r`: the `#` count and the index after the opening quote of a raw string.
fn raw_open(c: &[char], i: usize) -> Option<(usize, usize)> {
    if i > 0 && (c[i - 1].is_alphanumeric() || c[i - 1] == '_') {
        return None;
    }
    let mut j = i + 1;
    while c.get(j) == Some(&'#') {
        j += 1;
    }
    (c.get(j) == Some(&'"')).then_some((j - i - 1, j + 1))
}

fn is_ident(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

fn skip_ws(c: &[char], mut i: usize) -> usize {
    while i < c.len() && c[i].is_whitespace() {
        i += 1;
    }
    i
}

/// At `(`: the index after the matching `)`.
fn group_end(c: &[char], open: usize) -> usize {
    let mut depth = 0usize;
    let mut i = open;
    while i < c.len() {
        match c[i] {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => {
                depth -= 1;
                if depth == 0 {
                    return i + 1;
                }
            }
            _ => {}
        }
        i += 1;
    }
    c.len()
}

/// True when `args`, the text inside `unwrap_or(..)`, is an `Ordering` variant.
fn is_ordering_variant(args: &[char]) -> bool {
    let text: String = args.iter().filter(|ch| !ch.is_whitespace()).collect();
    let last = text.trim_end_matches(',').rsplit("::").next().unwrap_or("");
    ["Equal", "Less", "Greater"].contains(&last)
}

/// At the `(` of `partial_cmp(`: whether the method chain after the call
/// reaches `unwrap_or(<Ordering variant>)`. Arguments of other chain methods
/// are skipped; a `partial_cmp` inside them is a hit of its own.
fn chain_reaches_unwrap_or(c: &[char], open: usize) -> bool {
    let mut i = group_end(c, open);
    loop {
        i = skip_ws(c, i);
        if c.get(i) == Some(&'?') {
            i += 1;
            continue;
        }
        if c.get(i) != Some(&'.') {
            return false;
        }
        i = skip_ws(c, i + 1);
        let start = i;
        while i < c.len() && is_ident(c[i]) {
            i += 1;
        }
        let name: String = c[start..i].iter().collect();
        i = skip_ws(c, i);
        if c.get(i) != Some(&'(') {
            return false;
        }
        let end = group_end(c, i);
        if name == "unwrap_or" && is_ordering_variant(&c[i + 1..end - 1]) {
            return true;
        }
        i = end;
    }
}

fn scan(src: &str) -> Vec<Hit> {
    let c = strip(src);
    let mut hits = Vec::new();
    let mut line = 1;
    let mut depth = 0usize;
    // Enclosing named fns as (name, brace depth of the body).
    let mut frames: Vec<(String, usize)> = Vec::new();
    let mut pending: Option<String> = None;
    let mut parens = 0usize;
    let mut i = 0;
    while i < c.len() {
        match c[i] {
            '\n' => line += 1,
            '(' | '[' => parens += 1,
            ')' | ']' => parens = parens.saturating_sub(1),
            ';' if parens == 0 => pending = None,
            '{' => {
                depth += 1;
                if let Some(name) = pending.take() {
                    frames.push((name, depth));
                }
            }
            '}' => {
                if frames.last().is_some_and(|f| f.1 == depth) {
                    frames.pop();
                }
                depth = depth.saturating_sub(1);
            }
            ch if is_ident(ch) && (i == 0 || !is_ident(c[i - 1])) => {
                let mut j = i;
                while j < c.len() && is_ident(c[j]) {
                    j += 1;
                }
                let word: String = c[i..j].iter().collect();
                let k = skip_ws(&c, j);
                let prev_dot = c[..i].iter().rev().find(|x| !x.is_whitespace()) == Some(&'.');
                if word == "fn" && c.get(k).is_some_and(|&x| is_ident(x)) {
                    let mut e = k;
                    while e < c.len() && is_ident(c[e]) {
                        e += 1;
                    }
                    pending = Some(c[k..e].iter().collect());
                } else if word == "partial_cmp" && prev_dot && c.get(k) == Some(&'(') && chain_reaches_unwrap_or(&c, k) {
                    let func = frames.last().map_or("<file>".to_string(), |f| f.0.clone());
                    hits.push(Hit { line, func });
                }
                i = j;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    hits
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// Entries as `(path, fn)`; every entry needs a reason from `REASONS`.
fn parse_allow(text: &str) -> Result<Vec<(String, String)>, String> {
    let mut entries = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (key, reason) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let (path, func) = key.split_once(':').ok_or(format!("line {}: expected <path>:<fn>", n + 1))?;
        if !REASONS.iter().any(|r| reason.trim().starts_with(r)) {
            return Err(format!("line {}: `{key}` needs a reason starting with one of {REASONS:?}", n + 1));
        }
        let entry = (path.to_string(), func.to_string());
        if entries.contains(&entry) {
            return Err(format!("line {}: duplicate entry `{key}`", n + 1));
        }
        entries.push(entry);
    }
    Ok(entries)
}

const SELF_PATH: &str = "tests/float_order_lint.rs";

/// Every `(relative path, hit)` of `src/` and `tests/`, minus this file.
fn all_hits(root: &Path) -> Vec<(String, Hit)> {
    let mut files = Vec::new();
    rust_files(&root.join("tests"), &mut files);
    rust_files(&root.join("src"), &mut files);
    files.sort();
    let mut out = Vec::new();
    for file in files {
        let rel = file.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/");
        if rel == SELF_PATH {
            continue;
        }
        for hit in scan(&fs::read_to_string(&file).unwrap()) {
            out.push((rel.clone(), hit));
        }
    }
    out
}

fn allow_list(root: &Path) -> Vec<(String, String)> {
    parse_allow(&fs::read_to_string(root.join("tests/float-order-allow.txt")).unwrap())
        .unwrap_or_else(|e| panic!("tests/float-order-allow.txt: {e}"))
}

#[test]
fn no_partial_cmp_equal_outside_the_allow_list() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let allow = allow_list(root);
    let problems: Vec<String> = all_hits(root)
        .into_iter()
        .filter(|(rel, hit)| !allow.contains(&(rel.clone(), hit.func.clone())))
        .map(|(rel, hit)| format!("{rel}:{}: partial_cmp(..).unwrap_or(<Ordering>) in {}", hit.line, hit.func))
        .collect();
    assert!(
        problems.is_empty(),
        "not a total order on NaN; use total_cmp or add a reasoned line to tests/float-order-allow.txt:\n{}",
        problems.join("\n")
    );
}

#[test]
fn allow_list_has_no_stale_entry() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let used: BTreeSet<(String, String)> = all_hits(root).into_iter().map(|(rel, hit)| (rel, hit.func)).collect();
    let stale: Vec<String> = allow_list(root)
        .into_iter()
        .filter(|e| !used.contains(e))
        .map(|(path, func)| format!("{path}:{func}"))
        .collect();
    assert!(stale.is_empty(), "stale entries in tests/float-order-allow.txt:\n{}", stale.join("\n"));
}

#[cfg(test)]
mod scanner {
    use super::*;

    fn funcs(src: &str) -> Vec<(usize, String)> {
        scan(src).into_iter().map(|h| (h.line, h.func)).collect()
    }

    #[test]
    fn lint_sees_a_multi_line_comparator() {
        let src = "fn f(v: &mut [f64]) {\n    v.sort_by(|a, b| {\n        a\n            .partial_cmp(b)\n            .unwrap_or(\n                std::cmp::Ordering::Equal,\n            )\n    });\n}\n";
        assert_eq!(funcs(src), [(4, "f".into())]);
        let chained = "fn g(v: &mut [(f64, usize)]) { v.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Less).then(a.1.cmp(&b.1))); }\n";
        assert_eq!(funcs(chained), [(1, "g".into())]);
        let mapped = "fn h() { m.min_by(|a, b| a.partial_cmp(b).map(|o| o.reverse()).unwrap_or(Equal)); }\n";
        assert_eq!(funcs(mapped), [(1, "h".into())]);
    }

    #[test]
    fn lint_ignores_comments_and_strings() {
        let src = "fn f() {\n    // a.partial_cmp(b).unwrap_or(Equal)\n    /* a.partial_cmp(b).unwrap_or(Equal) */\n    let s = \"a.partial_cmp(b).unwrap_or(Equal)\";\n    let r = r#\"a.partial_cmp(b).unwrap_or(Equal)\"#;\n}\n";
        assert!(funcs(src).is_empty());
    }

    #[test]
    fn lint_ignores_unwrap_expect_and_option_uses() {
        let src = "fn f() {\n    v.sort_by(|a, b| a.partial_cmp(b).unwrap());\n    v.sort_by(|a, b| a.partial_cmp(b).expect(\"finite\"));\n    let o = a.partial_cmp(b).unwrap_or(7);\n}\nimpl PartialOrd for T { fn partial_cmp(&self, o: &Self) -> Option<Ordering> { Some(self.cmp(o)) } }\n";
        assert!(funcs(src).is_empty());
    }

    #[test]
    fn lint_names_the_innermost_fn() {
        let src = "fn outer() {\n    fn inner(a: f64, b: f64) -> Ordering { a.partial_cmp(&b).unwrap_or(Ordering::Equal) }\n}\n";
        assert_eq!(funcs(src), [(2, "inner".into())]);
    }

    #[test]
    fn allow_file_needs_a_known_reason_and_rejects_duplicates() {
        let ok = "# c\n\na.rs:f finite by construction: counts\nb.rs:g search path, pinned by #1431\nc.rs:h test code\n";
        assert_eq!(parse_allow(ok).unwrap().len(), 3);
        assert!(parse_allow("a.rs:f\n").is_err());
        assert!(parse_allow("a.rs:f because\n").is_err());
        assert!(parse_allow("a.rs:f test code\na.rs:f test code\n").is_err());
        assert!(parse_allow("a.rs test code\n").is_err());
    }
}
