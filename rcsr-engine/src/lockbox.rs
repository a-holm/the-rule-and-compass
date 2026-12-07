//! The 2026H2 crypto lockbox (issue #145).
//!
//! Every path that can train or evaluate on the holdout must go through
//! [`Guard`]. It refuses a window that overlaps the lockbox unless the caller
//! explicitly overrides it for a declared final test. The window is a UTC
//! half-open range; a window may abut the boundary but not cross it.
//!
//! ```text
//! 2026-07-01T00:00:00Z .. 2027-01-01T00:00:00Z
//! ```
//!
//! The same module also reports *coverage*: how many rows of a panel fall in the
//! lockbox and which UTC months they occupy. Builders (`prep`, `panel build`)
//! need that for provenance and must not silently drop the holdout, while
//! runners (`run`, `walkforward`) must refuse it.

/// Inclusive start of the 2026H2 lockbox (epoch seconds).
pub const LOCKBOX_START: i64 = 1_782_864_000;
/// Exclusive end of the 2026H2 lockbox (epoch seconds).
pub const LOCKBOX_END: i64 = 1_798_761_600;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lockbox {
    pub start: i64,
    pub end: i64,
}

impl Default for Lockbox {
    fn default() -> Self {
        Lockbox {
            start: LOCKBOX_START,
            end: LOCKBOX_END,
        }
    }
}

/// One UTC calendar month touched by the lockbox, with the rows observed there.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OverlapWindow {
    pub first_ts: i64,
    pub last_ts: i64,
    pub rows: usize,
}

/// How much of a row set falls inside the lockbox.
///
/// `rows == 0` means no overlap and `first_ts`/`last_ts` are zero. Windows are
/// grouped by UTC month, which is the granularity of the public archives and of
/// the monthly rebalance in a point-in-time panel.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Overlap {
    pub rows: usize,
    pub first_ts: i64,
    pub last_ts: i64,
    pub windows: Vec<OverlapWindow>,
}

impl Overlap {
    pub fn overlaps(&self) -> bool {
        self.rows > 0
    }
}

impl Lockbox {
    /// The pre-registered crypto lockbox.
    pub fn crypto_2026h2() -> Self {
        Self::default()
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        let (a, b) = s
            .split_once(',')
            .ok_or_else(|| format!("lockbox '{}' must be START,END", s))?;
        let start = parse_time_checked(a.trim()).map_err(|e| format!("bad lockbox start '{}': {}", a, e))?;
        let end = parse_time_checked(b.trim()).map_err(|e| format!("bad lockbox end '{}': {}", b, e))?;
        if end <= start {
            return Err("lockbox end must be after start".to_string());
        }
        Ok(Lockbox { start, end })
    }

    /// Refuse a half-open `[start, end)` window that intersects the lockbox.
    pub fn check(&self, start: i64, end: i64) -> Result<(), String> {
        if start < self.end && end > self.start {
            return Err(format!(
                "window [{}, {}) overlaps the lockbox [{}, {}) (2026H2); \
                 lock the holdout and use --allow-lockbox only for a declared final test",
                start, end, self.start, self.end
            ));
        }
        Ok(())
    }

    pub fn contains(&self, ts: i64) -> bool {
        self.start <= ts && ts < self.end
    }

    /// The label window `[t, t + purge)` of a row stamped `t` reaches the range
    /// `[start, end)`, or the `embargo` seconds after its end. A window that ends
    /// exactly at `start` does not reach it. A row has at least its own second,
    /// so `purge == 0` tests the stamp itself.
    pub fn reaches(&self, t: i64, purge: i64, embargo: i64) -> bool {
        crate::intervals::reaches(self.start, self.end, t, purge, embargo)
    }

    /// First stamp whose label window reaches the range.
    pub fn first_reaching(&self, purge: i64) -> i64 {
        self.start.saturating_sub(purge.max(1) - 1)
    }

    /// Count the timestamps inside the lockbox and group them by UTC month.
    pub fn overlap<I>(&self, times: I) -> Overlap
    where
        I: IntoIterator<Item = i64>,
    {
        self.overlap_reaching(times, 0, 0)
    }

    /// Like `overlap`, for the rows whose label window reaches the range.
    pub fn overlap_reaching<I>(&self, times: I, purge: i64, embargo: i64) -> Overlap
    where
        I: IntoIterator<Item = i64>,
    {
        let mut out = Overlap::default();
        let mut months: std::collections::BTreeMap<(i32, u32), OverlapWindow> =
            std::collections::BTreeMap::new();
        for ts in times {
            if !self.reaches(ts, purge, embargo) {
                continue;
            }
            if out.rows == 0 || ts < out.first_ts {
                out.first_ts = ts;
            }
            if out.rows == 0 || ts > out.last_ts {
                out.last_ts = ts;
            }
            out.rows += 1;
            let (y, m, _) = crate::ohlcv::civil_from_days(ts.div_euclid(86_400));
            let w = months.entry((y, m)).or_insert(OverlapWindow {
                first_ts: ts,
                last_ts: ts,
                rows: 0,
            });
            w.first_ts = w.first_ts.min(ts);
            w.last_ts = w.last_ts.max(ts);
            w.rows += 1;
        }
        out.windows = months.into_values().collect();
        out
    }

    /// JSON for a manifest block. `complete` is false for the pre-2027 archive
    /// (Oct–Dec 2026 are not published until 2027-02); `evaluated` is false
    /// unless a declared final test actually ran.
    pub fn json(&self, overlap: &Overlap, permitted: bool, complete: bool, evaluated: bool) -> String {
        let windows: Vec<String> = overlap
            .windows
            .iter()
            .map(|w| {
                format!(
                    "{{\"first_ts\":{},\"last_ts\":{},\"first_date\":{},\"last_date\":{},\"rows\":{}}}",
                    w.first_ts,
                    w.last_ts,
                    jstr(&date(w.first_ts)),
                    jstr(&date(w.last_ts)),
                    w.rows
                )
            })
            .collect();
        format!(
            "{{\"start\":{},\"end\":{},\"start_date\":{},\"end_date\":{},\
             \"permitted\":{},\"complete\":{},\"evaluated\":{},\
             \"rows\":{},\"first_ts\":{},\"last_ts\":{},\"windows\":[{}]}}",
            self.start,
            self.end,
            jstr(&date(self.start)),
            jstr(&date(self.end)),
            permitted,
            complete,
            evaluated,
            overlap.rows,
            overlap.first_ts,
            overlap.last_ts,
            windows.join(",")
        )
    }
}

/// The one guard every runner uses.
///
/// Without a declaration the guard covers the legacy 2026H2 box. A declared lock
/// (flag, store sidecar) replaces that box; the legacy literal is never added
/// to a declaration.
#[derive(Clone, Debug)]
pub struct Guard {
    pub lockbox: Lockbox,
    /// A second declared range (`locked_test_also`).
    pub also: Option<Lockbox>,
    /// Where the box came from: `None` for the legacy default, else a label such as
    /// `--locked-test` or `store sidecar`.
    pub origin: Option<String>,
    /// Explicit final-test override (`--allow-lockbox`).
    pub allow: bool,
    /// Free-text declaration echoed with the override (e.g. `final-2026h2`).
    pub declaration: Option<String>,
    /// A declared lock is enforced elsewhere (the run reads it under its own
    /// purge and embargo rules); the guard only reports its rows.
    report_only: bool,
}

impl Default for Guard {
    fn default() -> Self {
        Guard::new(false, None)
    }
}

impl Guard {
    /// The legacy 2026H2 box, for data that declares no locked test.
    pub fn new(allow: bool, declaration: Option<String>) -> Self {
        Guard {
            lockbox: Lockbox::crypto_2026h2(),
            also: None,
            origin: None,
            allow,
            declaration,
            report_only: false,
        }
    }

    /// The guard of a writer: the declared range and its second range, else the
    /// legacy box. `origin` names the declaring flag or file.
    pub fn for_writer(declared: Option<&Lockbox>, also: Option<&Lockbox>, origin: &str, allow: bool) -> Self {
        match declared {
            Some(l) => Guard {
                lockbox: *l,
                also: also.copied(),
                origin: Some(origin.to_string()),
                allow,
                declaration: None,
                report_only: false,
            },
            None => Guard::new(allow, None),
        }
    }

    /// The guard of a run whose resolved locked test is `declared`. A flag or a
    /// store declaration replaces the legacy box and is enforced by the run's own
    /// declared-range check, so this guard only reports rows; the protocol
    /// default and `--lockbox none` keep the legacy box.
    pub fn for_run(declared: Option<&Declared>, allow: bool) -> Self {
        match declared.filter(|d| d.strict()) {
            Some(d) => Guard {
                lockbox: d.lockbox,
                also: d.also,
                origin: Some(d.origin().to_string()),
                allow,
                declaration: None,
                report_only: true,
            },
            None => Guard::new(allow, None),
        }
    }

    fn boxes(&self) -> impl Iterator<Item = &Lockbox> {
        std::iter::once(&self.lockbox).chain(self.also.iter())
    }

    fn describe(&self, l: &Lockbox) -> String {
        match &self.origin {
            None => format!("[{}, {}) (2026H2)", l.start, l.end),
            Some(o) => format!("[{}, {}) (declared lock {} from {})", l.start, l.end, span(l), o),
        }
    }

    /// Refuse a named half-open window unless the override is set.
    pub fn check(&self, what: &str, start: i64, end: i64) -> Result<(), String> {
        if self.allow || self.report_only {
            return Ok(());
        }
        for l in self.boxes() {
            if start < l.end && end > l.start {
                return Err(format!(
                    "{}: window [{}, {}) overlaps the lockbox {}; \
                     lock the holdout and use --allow-lockbox only for a declared final test",
                    what,
                    start,
                    end,
                    self.describe(l)
                ));
            }
        }
        Ok(())
    }

    /// Refuse a row set if any timestamp is inside the lockbox. The returned
    /// coverage is that of the primary box.
    pub fn check_times(&self, what: &str, times: &[i64]) -> Result<Overlap, String> {
        let overlap = self.lockbox.overlap(times.iter().copied());
        if self.allow || self.report_only {
            return Ok(overlap);
        }
        for l in self.boxes() {
            let o = l.overlap(times.iter().copied());
            if o.overlaps() {
                return Err(format!(
                    "{}: {} row(s) in [{}, {}) overlap the lockbox {}; \
                     lock the holdout and use --allow-lockbox only for a declared final test",
                    what,
                    o.rows,
                    o.first_ts,
                    o.last_ts,
                    self.describe(l)
                ));
            }
        }
        Ok(overlap)
    }

    /// Coverage of an arbitrary row set, without refusing. Builders use this to
    /// record what they retained.
    pub fn overlap<I>(&self, times: I) -> Overlap
    where
        I: IntoIterator<Item = i64>,
    {
        self.lockbox.overlap(times)
    }
}

/// The range a manifest or report names as the guarded box: the declared one,
/// else the legacy 2026H2 box for undeclared data.
pub fn guarded_range(declared: Option<&Lockbox>) -> Lockbox {
    declared.copied().unwrap_or_else(Lockbox::crypto_2026h2)
}

/// Where the lookback embargo of a run came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbargoSource {
    /// Declared by the writer of the data (`lockbox_embargo` in a sidecar).
    Store,
    /// `--lockbox-embargo` widened the declared value.
    Flag,
    /// No declaration: `protocol::DEFAULT_LOCKBOX_EMBARGO_SECONDS`.
    ProtocolDefault,
    /// Raised to the target spec's label purge, which is longer than the declaration.
    LabelPurge,
}

impl EmbargoSource {
    pub fn as_str(self) -> &'static str {
        match self {
            EmbargoSource::Store => "store",
            EmbargoSource::Flag => "flag",
            EmbargoSource::ProtocolDefault => "protocol_default",
            EmbargoSource::LabelPurge => "label_purge",
        }
    }
}

/// Seconds after the end of a locked range whose rows still read locked bars.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Embargo {
    pub seconds: i64,
    pub source: EmbargoSource,
}

impl Embargo {
    pub const fn none() -> Self {
        Embargo { seconds: 0, source: EmbargoSource::ProtocolDefault }
    }

    pub const fn protocol_default() -> Self {
        Embargo { seconds: crate::protocol::DEFAULT_LOCKBOX_EMBARGO_SECONDS, source: EmbargoSource::ProtocolDefault }
    }
}

impl Default for Embargo {
    fn default() -> Self {
        Embargo::protocol_default()
    }
}

/// A locked test range and where it was declared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Declared {
    pub lockbox: Lockbox,
    /// `store`, `flag` or `protocol_default`.
    pub source: &'static str,
    /// The protocol default guarded next to a flag range on undeclared data.
    pub also: Option<Lockbox>,
    pub embargo: Embargo,
}

impl Declared {
    /// A range from the store or a flag fails closed (no time column, not epoch
    /// seconds). The protocol default only checks data that has epoch stamps.
    pub fn strict(&self) -> bool {
        self.source != "protocol_default"
    }

    /// `2024-06-01..2024-07-01 (store manifest)` for messages.
    pub fn describe(&self) -> String {
        format!("{}..{} ({})", date(self.lockbox.start), date(self.lockbox.end), self.origin())
    }

    pub fn origin(&self) -> &'static str {
        match self.source {
            "store" => "store manifest",
            "protocol_default" => "protocol default, opt out with --lockbox none",
            "flag+protocol_default" => "--lockbox; the protocol default is guarded too",
            _ => "--lockbox",
        }
    }

    /// Refuse a row set with a timestamp whose label window reaches the
    /// declared range or whose features read it: any stamp for which
    /// `Lockbox::reaches` holds. The error names the first offending
    /// row, the split side and the fix.
    pub fn check_times(&self, side: &str, time_name: &str, times: &[i64], purge: i64) -> Result<Overlap, String> {
        let overlap = self.check_range(&self.lockbox, self.origin(), side, time_name, times, purge)?;
        if let Some(also) = &self.also {
            self.check_range(also, "protocol default, opt out with --lockbox none", side, time_name, times, purge)?;
        }
        Ok(overlap)
    }

    fn check_range(
        &self,
        lockbox: &Lockbox,
        origin: &str,
        side: &str,
        time_name: &str,
        times: &[i64],
        purge: i64,
    ) -> Result<Overlap, String> {
        let purge = purge.max(0);
        let embargo = self.embargo.seconds.max(0);
        let overlap = lockbox.overlap_reaching(times.iter().copied(), purge, embargo);
        if overlap.overlaps() {
            let after = overlap.first_ts >= lockbox.end;
            let subject = if after {
                format!("{} row(s) whose features read the declared locked test", group_digits(overlap.rows))
            } else if purge == 0 {
                format!("{} row(s) in the declared locked test", group_digits(overlap.rows))
            } else {
                format!(
                    "{} row(s) whose label window reaches the declared locked test",
                    group_digits(overlap.rows)
                )
            };
            let mut notes = String::new();
            if purge > 0 && !after {
                notes.push_str(&format!("; label end = stamp + {} s", purge));
            }
            if self.embargo.seconds > 0 {
                notes.push_str(&format!(
                    "; lookback embargo {} s after the end ({})",
                    self.embargo.seconds,
                    match self.embargo.source {
                        EmbargoSource::Store => "declared with the data",
                        EmbargoSource::Flag => "--lockbox-embargo",
                        EmbargoSource::ProtocolDefault => "protocol default",
                        EmbargoSource::LabelPurge => "the label purge of the target spec",
                    }
                ));
            }
            return Err(format!(
                "{} has {} {}..{} ({}{}; first row {}). \
                 Exclude them: --exclude '{} >= {} and {} < {}', or read the locked test only with \
                 rcsr walkforward --locked-test or rcsr ladder --locked-test",
                side,
                subject,
                date(lockbox.start),
                date(lockbox.end),
                origin,
                notes,
                crate::protocol::iso(overlap.first_ts as f64),
                time_name,
                lockbox.first_reaching(purge),
                time_name,
                lockbox.end + embargo
            ));
        }
        Ok(overlap)
    }
}

fn group_digits(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

impl Lockbox {
    /// The `locked_test` object stored with a panel, CSV or enrich output.
    pub fn declaration_json(&self, source: &str) -> String {
        format!(
            "{{\"start\":{},\"end\":{},\"start_date\":{},\"end_date\":{},\"source\":{}}}",
            self.start,
            self.end,
            jstr(&date(self.start)),
            jstr(&date(self.end)),
            jstr(source)
        )
    }

    /// Read a `"locked_test_also":{...}` object (a second guarded range).
    pub fn also_from_declaration(text: &str) -> Option<Lockbox> {
        let obj = crate::manifest::object(text, "locked_test_also")?;
        let (start, end) = (int_field(obj, "start")?, int_field(obj, "end")?);
        (end > start).then_some(Lockbox { start, end })
    }

    /// Read a `"locked_test":{...}` object from sidecar or manifest text.
    pub fn from_declaration(text: &str) -> Option<Lockbox> {
        let obj = crate::manifest::object(text, "locked_test")?;
        let (start, end) = (int_field(obj, "start")?, int_field(obj, "end")?);
        (end > start).then_some(Lockbox { start, end })
    }
}

/// An integer JSON field `"key":N`.
pub fn int_field(text: &str, key: &str) -> Option<i64> {
    let needle = format!("\"{}\":", key);
    let rest = &text[text.find(&needle)? + needle.len()..];
    let end = rest
        .char_indices()
        .find(|(i, c)| !(c.is_ascii_digit() || (*i == 0 && *c == '-')))
        .map(|(i, _)| i)
        .unwrap_or(rest.len());
    rest[..end].parse().ok()
}

/// Sidecar that carries a declaration for a CSV (or any file without a
/// manifest of its own).
pub fn sidecar_path(data_path: &str) -> String {
    format!("{}.lockbox.json", data_path)
}

/// Where the locked test of a run came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Flag,
    FlagAndDefault,
    Store,
    ProtocolDefault,
    None,
}

impl Source {
    pub fn as_str(self) -> &'static str {
        match self {
            Source::Flag => "flag",
            Source::FlagAndDefault => "flag+protocol_default",
            Source::Store => "store",
            Source::ProtocolDefault => "protocol_default",
            Source::None => "none",
        }
    }
}

/// A refused resolution. `exit` is 2 for a usage error and 3 for an input error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolveError {
    pub exit: i32,
    pub message: String,
}

fn usage(message: String) -> ResolveError {
    ResolveError { exit: 2, message }
}

fn input(message: String) -> ResolveError {
    ResolveError { exit: 3, message }
}

/// The locked test of a run, its source and every file that declared a range.
#[derive(Clone, Debug)]
pub struct Resolved {
    /// `None` only for an explicit `--lockbox none`.
    pub range: Option<Lockbox>,
    pub source: Source,
    /// The protocol default guarded next to a flag range on undeclared data.
    pub also: Option<Lockbox>,
    pub declared_in: Vec<(String, Lockbox)>,
    /// Seconds after each range end whose rows still read the range.
    pub embargo: Embargo,
    /// The verified retirement a `--retired` record gave.
    pub retired: Option<crate::retire::Retirement>,
}

impl Resolved {
    /// The active range as a [`Declared`], or `None` for `--lockbox none`.
    pub fn declared(&self) -> Option<Declared> {
        self.range.map(|lockbox| Declared { lockbox, source: self.source.as_str(), also: self.also, embargo: self.embargo })
    }

    /// Every guarded range: the primary one, then the protocol default added to a flag.
    pub fn ranges(&self) -> Vec<Lockbox> {
        self.range.into_iter().chain(self.also).collect()
    }

    /// The range a derived sidecar declares as `locked_test`: the union when
    /// the two ranges overlap or touch. When they are disjoint, a flag on
    /// undeclared data declares the protocol default first; a stored pair
    /// keeps its roles.
    pub fn sidecar_range(&self) -> Option<Lockbox> {
        match (self.range, self.also) {
            (Some(f), Some(d)) if f.start <= d.end && f.end >= d.start => {
                Some(Lockbox { start: f.start.min(d.start), end: f.end.max(d.end) })
            }
            (Some(_), Some(d)) if self.source == Source::FlagAndDefault => Some(d),
            (r, _) => r,
        }
    }

    /// The guarded range `sidecar_range` leaves out when the two are disjoint.
    pub fn sidecar_also(&self) -> Option<Lockbox> {
        match (self.range, self.also) {
            (Some(f), Some(d)) if !(f.start <= d.end && f.end >= d.start) => {
                if self.source == Source::FlagAndDefault {
                    Some(f)
                } else {
                    Some(d)
                }
            }
            _ => None,
        }
    }

    /// The `lockbox` object fields of a report: declared range, source, the
    /// files that declared it, rows in scope and whether the range was read.
    pub fn report_fields(&self, rows_in_scope: usize, evaluated: bool, checked: bool) -> String {
        self.fields(rows_in_scope, evaluated, checked, true)
    }

    /// Hashed form of `report_fields`: each declaring file is named by its carrier, not its path.
    pub fn hashed_report_fields(&self, rows_in_scope: usize, evaluated: bool, checked: bool) -> String {
        self.fields(rows_in_scope, evaluated, checked, false)
    }

    fn fields(&self, rows_in_scope: usize, evaluated: bool, checked: bool, paths: bool) -> String {
        let range_json = |r: &Option<Lockbox>| match r {
            Some(l) => format!(
                "{{\"start\":{},\"end\":{},\"start_date\":{},\"end_date\":{}}}",
                l.start,
                l.end,
                jstr(&date(l.start)),
                jstr(&date(l.end))
            ),
            None => "null".to_string(),
        };
        let (declared, also) = (range_json(&self.range), range_json(&self.also));
        let files: Vec<String> = self
            .declared_in
            .iter()
            .map(|(f, l)| {
                format!(
                    "{{\"{}\":{},\"start_date\":{},\"end_date\":{}}}",
                    if paths { "file" } else { "carrier" },
                    jstr(if paths { f } else { carrier(f) }),
                    jstr(&date(l.start)),
                    jstr(&date(l.end))
                )
            })
            .collect();
        format!(
            "\"declared\":{},\"also\":{},\"source\":{},\"declared_in\":[{}],\"embargo_seconds\":{},\"embargo_source\":{},\"rows_in_scope\":{},\"evaluated\":{},\"checked\":{}{}",
            declared,
            also,
            jstr(self.source.as_str()),
            files.join(","),
            self.embargo.seconds,
            jstr(self.embargo.source.as_str()),
            rows_in_scope,
            evaluated,
            checked,
            self.retired_member()
        )
    }

    /// The `,"retired":{...}` member of a report or sidecar, or nothing.
    pub fn retired_member(&self) -> String {
        self.retired.as_ref().map(crate::retire::Retirement::member).unwrap_or_default()
    }

    /// Append a `lockbox` object to a JSON report object.
    pub fn splice_report(&self, json: &str, rows_in_scope: usize, evaluated: bool, checked: bool) -> String {
        let body = json.trim_end();
        let body = body.strip_suffix('}').unwrap_or(body);
        format!(
            "{},\"lockbox\":{{{}}}}}",
            body,
            self.report_fields(rows_in_scope, evaluated, checked)
        )
    }

    /// `splice_report` with the hashed form of the fields.
    pub fn splice_hashed_report(&self, json: &str, rows_in_scope: usize, evaluated: bool, checked: bool) -> String {
        let body = json.trim_end();
        let body = body.strip_suffix('}').unwrap_or(body);
        format!(
            "{},\"lockbox\":{{{}}}}}",
            body,
            self.hashed_report_fields(rows_in_scope, evaluated, checked)
        )
    }
}

const CARRIERS: [&str; 4] = ["lockbox.json", "schema.json", "manifest.json", "enrich.json"];

fn carrier(file: &str) -> &str {
    CARRIERS
        .iter()
        .find(|e| file.ends_with(&format!(".{}", e)))
        .copied()
        .unwrap_or("")
}

/// Largest file a sidecar hashes; bigger files are bound by their byte count only.
const SIDECAR_HASH_LIMIT: u64 = 2 << 30;

/// Check a `.lockbox.json` that records the bytes and SHA-256 of the file it
/// declares. A sidecar without the fields (hand-written) is not checked.
fn check_sidecar_binding(data_path: &str, file: &str, text: &str) -> Result<(), ResolveError> {
    let Some(want_bytes) = int_field(text, "data_bytes") else {
        return Ok(());
    };
    let Ok(meta) = std::fs::metadata(data_path) else {
        return Ok(());
    };
    let want_sha = crate::manifest::string_field(text, "data_sha256");
    let stale = |sha: &str| {
        input(format!(
            "stale {}: it declares {} with sha256 {}, the file has {}; \
             remove it or write it again with the data",
            file,
            data_path,
            want_sha.as_deref().unwrap_or("unrecorded"),
            sha
        ))
    };
    if meta.len() as i64 != want_bytes {
        return Err(stale(&format!("{} bytes (the sidecar records {})", meta.len(), want_bytes)));
    }
    if let (Some(want), true) = (&want_sha, meta.len() <= SIDECAR_HASH_LIMIT) {
        let have = crate::manifest::sha256_file(data_path).map_err(input)?;
        if &have != want {
            return Err(stale(&have));
        }
    }
    Ok(())
}

/// Every locked-test declaration of `data_path`, in carrier order. A carrier
/// that has a `locked_test` object which does not parse is an input error, and
/// so is a `.lockbox.json` that no longer matches its data file.
pub fn declarations(data_path: &str) -> Result<Vec<(String, Lockbox)>, ResolveError> {
    let mut out = Vec::new();
    if data_path.is_empty() || data_path == "-" {
        return Ok(out);
    }
    for ext in CARRIERS {
        let file = format!("{}.{}", data_path, ext);
        let Ok(text) = std::fs::read_to_string(&file) else {
            continue;
        };
        if crate::manifest::object(&text, "locked_test").is_none() {
            continue;
        }
        if ext == "lockbox.json" {
            check_sidecar_binding(data_path, &file, &text)?;
        }
        match Lockbox::from_declaration(&text) {
            Some(lb) => out.push((file, lb)),
            None => {
                return Err(input(format!(
                    "{}: unreadable locked_test declaration (needs integer start < end)",
                    file
                )))
            }
        }
    }
    Ok(out)
}

/// The ranges every declaration of `data_path` agrees on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stored {
    /// The first file that declares them.
    pub file: String,
    pub range: Lockbox,
    /// A second guarded range (`locked_test_also`).
    pub also: Option<Lockbox>,
}

impl Stored {
    pub fn describe(&self) -> String {
        match &self.also {
            Some(a) => format!("{} + {}", span(&self.range), span(a)),
            None => span(&self.range),
        }
    }
}

/// The ranges every declaration of `data_path` agrees on. Two files that
/// disagree are an input error.
pub fn stored_all(data_path: &str) -> Result<Option<Stored>, ResolveError> {
    let declared_in = declarations(data_path)?;
    let with_also: Vec<Stored> = declared_in
        .into_iter()
        .map(|(file, range)| {
            let also = std::fs::read_to_string(&file).ok().and_then(|t| Lockbox::also_from_declaration(&t));
            Stored { file, range, also }
        })
        .collect();
    if let Some(first) = with_also.first() {
        if let Some(other) = with_also.iter().find(|s| s.range != first.range || s.also != first.also) {
            return Err(input(format!(
                "{}: conflicting locked-test declarations: {} {}, {} {}; remove the stale file",
                data_path,
                first.file,
                first.describe(),
                other.file,
                other.describe()
            )));
        }
    }
    Ok(with_also.into_iter().next())
}

/// The primary range every declaration of `data_path` agrees on, with the first
/// file that declares it.
pub fn stored(data_path: &str) -> Result<Option<(String, Lockbox)>, ResolveError> {
    Ok(stored_all(data_path)?.map(|s| (s.file, s.range)))
}

/// The protocol default locked test, 2025-07-01..2026-07-01.
pub fn protocol_default() -> Lockbox {
    let (start, end) = crate::protocol::default_locked_range();
    Lockbox { start: start as i64, end: end as i64 }
}

pub fn span(l: &Lockbox) -> String {
    format!("{}..{}", date(l.start), date(l.end))
}

/// One `lockbox_embargo` declaration: `seconds`, the column that sets it, the rule.
pub fn embargo_json(seconds: i64, column: &str, rule: &str, bar_seconds: i64) -> String {
    format!(
        "{{\"seconds\":{},\"column\":{},\"rule\":{},\"bar_seconds\":{}}}",
        seconds,
        jstr(column),
        jstr(rule),
        bar_seconds
    )
}

/// The `lockbox_embargo` seconds one carrier text declares.
pub fn embargo_from_declaration(text: &str) -> Option<i64> {
    let obj = crate::manifest::object(text, "lockbox_embargo")?;
    int_field(obj, "seconds").filter(|s| (0..=crate::intervals::MAX_SECONDS).contains(s))
}

/// The largest `lockbox_embargo.seconds` over the carriers of `data_path`, with
/// the first file that declares it. Carriers may differ (a later writer knows
/// more columns); the largest wins. A carrier whose member is unreadable is an
/// input error.
pub fn declared_embargo(data_path: &str) -> Result<Option<(String, i64)>, ResolveError> {
    let mut best: Option<(String, i64)> = None;
    if data_path.is_empty() || data_path == "-" {
        return Ok(None);
    }
    for ext in CARRIERS {
        let file = format!("{}.{}", data_path, ext);
        let Ok(text) = std::fs::read_to_string(&file) else {
            continue;
        };
        if crate::manifest::object(&text, "lockbox_embargo").is_none() {
            continue;
        }
        let Some(s) = embargo_from_declaration(&text) else {
            return Err(input(format!(
                "{}: unreadable lockbox_embargo declaration (needs integer seconds in 0..={})",
                file,
                crate::intervals::MAX_SECONDS
            )));
        };
        if best.as_ref().map_or(true, |(_, b)| s > *b) {
            best = Some((file, s));
        }
    }
    Ok(best)
}

/// Resolve the locked test of a run: flag, else store declaration, else the
/// protocol default. `--lockbox none` is the only opt-out and is refused when
/// the data declares a range. A flag may widen a store declaration, never
/// narrow it. Conflicting store declarations are refused. The embargo is the
/// declared one, else the protocol default.
pub fn resolve(flag: Option<&str>, data_path: &str) -> Result<Resolved, ResolveError> {
    resolve_with(flag, None, data_path)
}

/// [`resolve`] with `--lockbox-embargo SECONDS`: it widens the declared embargo
/// and is refused when smaller.
pub fn resolve_with(flag: Option<&str>, embargo_flag: Option<&str>, data_path: &str) -> Result<Resolved, ResolveError> {
    resolve_retired(flag, embargo_flag, data_path, None)
}

/// [`resolve_with`] with `--retired RECORD`: the path of a record written by
/// `rcsr protocol retire`. A record covering the protocol default drops it from
/// the guard of a flag range on undeclared data.
pub fn resolve_retired(flag: Option<&str>, embargo_flag: Option<&str>, data_path: &str, retired: Option<&str>) -> Result<Resolved, ResolveError> {
    let retired = retired.map(crate::retire::Retirement::load).transpose()?;
    let mut r = resolve_ranges(flag, data_path, retired)?;
    for (file, l) in r.declared_in.iter().map(|(f, l)| (f.as_str(), l)).chain(r.also.iter().map(|l| ("the second guarded range", l))) {
        for t in [l.start, l.end] {
            crate::intervals::bounded_stamp(t, &format!("{}: the locked_test stamp", file)).map_err(input)?;
        }
    }
    let flagged = matches!(r.source, Source::Flag | Source::FlagAndDefault);
    for t in r.range.iter().flat_map(|l| [l.start, l.end]) {
        if flagged {
            crate::intervals::bounded_stamp(t, "--lockbox: the stamp").map_err(usage)?;
        } else {
            crate::intervals::bounded_stamp(t, "the declared locked test: the stamp").map_err(input)?;
        }
    }
    let requested = match embargo_flag {
        None => None,
        Some(s) => match s.trim().parse::<i64>() {
            Ok(v) if v >= 0 => Some(crate::intervals::bounded_span(v, "--lockbox-embargo").map_err(usage)?),
            _ => return Err(usage(format!("--lockbox-embargo: '{}' is not a number of seconds >= 0", s))),
        },
    };
    if r.range.is_none() {
        r.embargo = Embargo::none();
        return Ok(r);
    }
    let (base, file) = match declared_embargo(data_path)? {
        Some((file, s)) => (Embargo { seconds: s, source: EmbargoSource::Store }, Some(file)),
        None => (Embargo::protocol_default(), None),
    };
    r.embargo = match requested {
        Some(v) if v < base.seconds => {
            return Err(usage(format!(
                "--lockbox-embargo {} is smaller than the embargo {} s{}; a flag may widen it, never narrow it",
                v,
                base.seconds,
                match &file {
                    Some(f) => format!(" declared by {}", f),
                    None => " of the protocol default".to_string(),
                }
            )))
        }
        Some(v) if v > base.seconds => Embargo { seconds: v, source: EmbargoSource::Flag },
        _ => base,
    };
    Ok(r)
}

fn resolve_ranges(flag: Option<&str>, data_path: &str, retired: Option<crate::retire::Retirement>) -> Result<Resolved, ResolveError> {
    let explicit = match flag {
        None => None,
        Some(s) if s.trim().eq_ignore_ascii_case("none") => Some(None),
        Some(s) => Some(Some(Lockbox::parse(s).map_err(|e| usage(format!("--lockbox: {}", e)))?)),
    };
    let stored = stored_all(data_path)?;
    let declared_in = declarations(data_path)?;
    let covers = |f: &Lockbox, l: &Lockbox| f.start <= l.start && f.end >= l.end;
    let resolved = match (explicit, stored) {
        (Some(None), Some(s)) => Err(usage(format!(
            "--lockbox none is refused: {} declares the locked test {}",
            s.file,
            s.describe()
        ))),
        (Some(None), None) => Ok(Resolved { range: None, source: Source::None, also: None, declared_in, embargo: Embargo::none(), retired: None }),
        (Some(Some(f)), Some(s)) if !(covers(&f, &s.range) && s.also.map_or(true, |a| covers(&f, &a))) => Err(usage(format!(
            "--lockbox {} does not cover the declared locked test {} ({})",
            span(&f),
            s.describe(),
            s.file
        ))),
        (Some(Some(f)), Some(_)) => Ok(Resolved { range: Some(f), source: Source::Flag, also: None, declared_in, embargo: Embargo::none(), retired: None }),
        (Some(Some(f)), None) => {
            let d = protocol_default();
            let (source, also) = if f.start <= d.start && f.end >= d.end {
                (Source::Flag, None)
            } else {
                (Source::FlagAndDefault, Some(d))
            };
            Ok(Resolved { range: Some(f), source, also, declared_in, embargo: Embargo::none(), retired: None })
        }
        (None, Some(s)) => Ok(Resolved { range: Some(s.range), source: Source::Store, also: s.also, declared_in, embargo: Embargo::none(), retired: None }),
        (None, None) => Ok(Resolved {
            range: Some(protocol_default()),
            source: Source::ProtocolDefault,
            also: None,
            declared_in,
            embargo: Embargo::none(),
            retired: None,
        }),
    }?;
    match retired {
        Some(r) => apply_retired(resolved, r),
        None => Ok(resolved),
    }
}

/// Drop the protocol default from the guard when the record covers it. The
/// record never frees a range a declaration or the flag still names: those
/// overlapping it are refused (exit 2).
fn apply_retired(mut r: Resolved, retired: crate::retire::Retirement) -> Result<Resolved, ResolveError> {
    if r.range.is_none() || r.source == Source::ProtocolDefault {
        return Err(usage("--retired needs --lockbox START,END naming the new locked range".to_string()));
    }
    if r.source == Source::FlagAndDefault {
        let d = protocol_default();
        if !(retired.range.start <= d.start && retired.range.end >= d.end) {
            return Err(usage(format!(
                "--retired range {} does not cover the protocol default {}",
                span(&retired.range),
                span(&d)
            )));
        }
        r.also = None;
        r.source = Source::Flag;
    }
    for l in r.range.iter().chain(r.also.iter()).chain(r.declared_in.iter().map(|(_, l)| l)) {
        retired.check_new_range(l, "the locked range")?;
    }
    r.retired = Some(retired);
    Ok(r)
}

/// Write the CSV sidecar for a declaration. It records the bytes and SHA-256 of
/// `data_path`, so the declaration cannot outlive a rewrite of the file.
pub fn write_sidecar(data_path: &str, lockbox: &Lockbox, source: &str) -> Result<(), String> {
    write_sidecar_with(data_path, lockbox, source, "")
}

/// `write_sidecar` with extra top-level JSON members (each starting with a comma).
pub fn write_sidecar_with(data_path: &str, lockbox: &Lockbox, source: &str, extra: &str) -> Result<(), String> {
    let p = sidecar_path(data_path);
    let binding = match std::fs::metadata(data_path) {
        Ok(meta) => {
            let sha = if meta.len() <= SIDECAR_HASH_LIMIT {
                format!(",\"data_sha256\":{}", jstr(&crate::manifest::sha256_file(data_path)?))
            } else {
                String::new()
            };
            format!(",\"data_bytes\":{}{}", meta.len(), sha)
        }
        Err(_) => String::new(),
    };
    crate::atomic::write_text_atomic(
        &p,
        &format!("{{\"locked_test\":{}{}{}}}\n", lockbox.declaration_json(source), extra, binding),
    )
    .map_err(|e| format!("{}: {}", p, e))
}

/// What a writer's `--locked-test` said about its output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keep {
    /// The flag was not given.
    Unset,
    /// `--locked-test none`: drop the declaration.
    Remove,
    /// `--locked-test START,END`.
    Range(Lockbox),
}

impl Keep {
    /// The label a writer guard names for a declaration: the flag when it gave the range, else the file that declared it.
    pub fn origin(self) -> &'static str {
        match self {
            Keep::Range(_) => "--locked-test",
            _ => "store sidecar",
        }
    }

    pub fn parse(s: &str) -> Result<Keep, String> {
        if s.trim().eq_ignore_ascii_case("none") {
            Ok(Keep::Remove)
        } else {
            Lockbox::parse(s).map(Keep::Range)
        }
    }
}

/// The locked test a writer gives its output `out`, built from `input`.
///
/// A writer never drops or changes a declaration silently: when `out` or
/// `input` declares a range, the writer repeats it with `--locked-test START,END`
/// or removes it with `--locked-test none` (refused while `input` declares it).
/// A flag may widen the range of `input`, never narrow it. When `input` declares
/// and the flag is absent, the output inherits the range.
pub fn output_declaration(out: &str, input: Option<&str>, keep: Keep) -> Result<Option<Lockbox>, ResolveError> {
    let old = stored(out)?;
    let inherited = match input {
        Some(p) if p != out => stored(p)?,
        _ => None,
    };
    let refuse = |file: &str, l: &Lockbox, why: &str| {
        usage(format!(
            "{} declares the locked test {} ({}); {}; pass --locked-test {},{} to keep it or --locked-test none to remove it",
            out,
            span(l),
            file,
            why,
            date(l.start),
            date(l.end)
        ))
    };
    match keep {
        Keep::Remove => match inherited {
            Some((file, l)) => Err(usage(format!(
                "--locked-test none is refused: {} declares the locked test {}",
                file,
                span(&l)
            ))),
            None => Ok(None),
        },
        Keep::Range(r) => {
            if let Some((file, l)) = &inherited {
                if !(r.start <= l.start && r.end >= l.end) {
                    return Err(usage(format!(
                        "--locked-test {} does not cover the locked test {} declared by {}",
                        span(&r),
                        span(l),
                        file
                    )));
                }
            }
            match old {
                Some((file, o)) if o != r => Err(refuse(&file, &o, "the run would change it")),
                _ => Ok(Some(r)),
            }
        }
        Keep::Unset => match (old, inherited) {
            (Some((_, o)), Some((_, i))) if o == i => Ok(Some(i)),
            (Some((file, o)), _) => Err(refuse(&file, &o, "the run declares none")),
            (None, Some((_, i))) => Ok(Some(i)),
            (None, None) => Ok(None),
        },
    }
}

/// After a writer replaced `out`: delete the `.lockbox.json` sidecar of the old
/// bytes (when the writer did not write it itself) and refuse any other carrier
/// the writer left that declares another range than `declared`.
pub fn finish_output(out: &str, declared: Option<&Lockbox>, wrote: &[&str]) -> Result<(), ResolveError> {
    for ext in CARRIERS {
        if wrote.contains(&ext) {
            continue;
        }
        let file = format!("{}.{}", out, ext);
        let Ok(text) = std::fs::read_to_string(&file) else {
            continue;
        };
        let Some(old) = Lockbox::from_declaration(&text) else {
            continue;
        };
        if ext == "lockbox.json" {
            std::fs::remove_file(&file).map_err(|e| input(format!("{}: {}", file, e)))?;
        } else if declared != Some(&old) {
            return Err(input(format!(
                "stale {}: it declares the locked test {} but {} now declares {}; remove it",
                file,
                span(&old),
                out,
                declared.map_or("none".to_string(), span)
            )));
        }
    }
    Ok(())
}

/// A writer that declares `also` next to `declared` must not leave another carrier of `out` that declares
/// the same primary range without it: readers refuse that pair as conflicting declarations.
pub fn check_also_carriers(out: &str, declared: Option<&Lockbox>, also: Option<&Lockbox>) -> Result<(), ResolveError> {
    let Some(declared) = declared else { return Ok(()) };
    for ext in CARRIERS {
        if ext == "enrich.json" {
            continue;
        }
        let file = format!("{}.{}", out, ext);
        let Ok(text) = std::fs::read_to_string(&file) else { continue };
        let Some(old) = Lockbox::from_declaration(&text) else { continue };
        if &old == declared && Lockbox::also_from_declaration(&text).as_ref() != also {
            return Err(input(format!(
                "stale {}: it declares the locked test {} without the second range {} that {} now declares; remove it",
                file,
                span(&old),
                also.map_or("none".to_string(), span),
                out
            )));
        }
    }
    Ok(())
}

/// The second range the input declares, when `declared` is the range it declares.
pub fn inherited_also(input: &str, declared: Option<&Lockbox>) -> Result<Option<Lockbox>, String> {
    Ok(stored_all(input)
        .map_err(|e| e.message)?
        .filter(|s| Some(&s.range) == declared)
        .and_then(|s| s.also))
}

/// The `,"lockbox_embargo":{...}` member for an embargo object text, or nothing.
pub fn embargo_member(embargo: Option<&str>) -> String {
    embargo.map(|e| format!(",\"lockbox_embargo\":{}", e)).unwrap_or_default()
}

/// The `,"locked_test_also":{...}` member for a second guarded range, or nothing.
pub fn also_json(also: Option<&Lockbox>, source: &str) -> String {
    also.map(|a| format!(",\"locked_test_also\":{}", a.declaration_json(source))).unwrap_or_default()
}

/// Put a `"locked_test"` object (and a second range) first in a JSON object text.
pub fn insert_declaration(text: &str, lockbox: &Lockbox, also: Option<&Lockbox>, embargo: Option<&str>, source: &str) -> String {
    let at = text.find('{').map_or(0, |i| i + 1);
    let mut out = text.to_string();
    out.insert_str(
        at,
        &format!("\"locked_test\":{}{}{},", lockbox.declaration_json(source), also_json(also, source), embargo_member(embargo)),
    );
    out
}

/// Put a `"lockbox_embargo"` object first in a JSON object text.
pub fn insert_embargo(text: &str, embargo: &str) -> String {
    let at = text.find('{').map_or(0, |i| i + 1);
    let mut out = text.to_string();
    out.insert_str(at, &format!("\"lockbox_embargo\":{},", embargo));
    out
}

const TIME_FORM: &str = "expected YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS";

fn all_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

fn two_digits(s: &str) -> Option<u32> {
    if s.len() == 2 && all_digits(s) {
        s.parse().ok()
    } else {
        None
    }
}

/// The date of an unsigned 8-digit text `YYYYMMDD` that names an existing day of the years 1900 to 2200.
fn compact_date(s: &str) -> Option<(i32, u32, u32)> {
    if s.len() != 8 || !all_digits(s) {
        return None;
    }
    let (y, m, d) = (s[..4].parse::<i32>().ok()?, s[4..6].parse::<u32>().ok()?, s[6..].parse::<u32>().ok()?);
    let exists = (1..=12).contains(&m) && (1..=crate::ohlcv::days_in_month(y, m)).contains(&d);
    ((1900..=2200).contains(&y) && exists).then_some((y, m, d))
}

/// Parse epoch seconds or `YYYY-MM-DD` / `YYYY-MM-DDTHH:MM:SS` with an optional final `Z` (UTC).
pub fn parse_time(s: &str) -> Option<i64> {
    parse_time_checked(s).ok()
}

/// [`parse_time`] with the reason a text is refused.
pub fn parse_time_checked(s: &str) -> Result<i64, String> {
    if all_digits(s) || s.strip_prefix('-').is_some_and(all_digits) {
        if let Some((y, m, d)) = compact_date(s) {
            return Err(format!("looks like a compact date; write {y:04}-{m:02}-{d:02}, or epoch seconds"));
        }
        return s.parse().map_err(|_| "epoch seconds out of range".to_string());
    }
    let s = s.strip_suffix('Z').unwrap_or(s);
    let (date, clock) = match s.split_once('T') {
        Some((date, clock)) => (date, Some(clock)),
        None => (s, None),
    };
    let d: Vec<&str> = date.split('-').collect();
    if d.len() != 3 || d[0].len() != 4 || !all_digits(d[0]) {
        return Err(TIME_FORM.to_string());
    }
    let y: i32 = d[0].parse().map_err(|_| TIME_FORM.to_string())?;
    let m = two_digits(d[1]).ok_or_else(|| TIME_FORM.to_string())?;
    let day = two_digits(d[2]).ok_or_else(|| TIME_FORM.to_string())?;
    let (h, mi, sec) = match clock {
        None => (0, 0, 0),
        Some(clock) => {
            let c: Vec<&str> = clock.split(':').collect();
            if c.len() != 3 {
                return Err(TIME_FORM.to_string());
            }
            let field = |x: &str| two_digits(x).ok_or_else(|| TIME_FORM.to_string());
            (field(c[0])?, field(c[1])?, field(c[2])?)
        }
    };
    if !(1..=12).contains(&m) {
        return Err(format!("month {m} is out of range"));
    }
    if day < 1 || day > crate::ohlcv::days_in_month(y, m) {
        return Err(format!("day {day} is out of range for {y:04}-{m:02}"));
    }
    for (name, v, max) in [("hour", h, 23), ("minute", mi, 59), ("second", sec, 59)] {
        if v > max {
            return Err(format!("{name} {v} is out of range"));
        }
    }
    Ok(crate::ohlcv::days_from_civil(y, m, day) * 86_400 + i64::from(h) * 3_600 + i64::from(mi) * 60 + i64::from(sec))
}

/// Whether a numeric time range is plausible Unix seconds (2000..2100). This
/// keeps the crypto lockbox from rejecting datasets whose time column is a row
/// index, days-since-epoch or a year fraction.
pub fn plausible_epoch_seconds(min: f64, max: f64) -> bool {
    const Y2000: f64 = 946_684_800.0;
    const Y2100: f64 = 4_102_444_800.0;
    min.is_finite() && max.is_finite() && min >= Y2000 && max <= Y2100
}

pub(crate) fn date(ts: i64) -> String {
    let (y, m, d) = crate::ohlcv::civil_from_days(ts.div_euclid(86_400));
    format!("{:04}-{:02}-{:02}", y, m, d)
}

fn jstr(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = std::fmt::Write::write_fmt(&mut out, format_args!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reaches_is_half_open_at_both_edges() {
        let l = Lockbox { start: 1_000, end: 2_000 };
        let (p, e) = (100, 50);
        let table = [
            (1_000 - p - 1, false),
            (1_000 - p, false),
            (1_000 - p + 1, true),
            (1_999, true),
            (2_000 + e - 1, true),
            (2_000 + e, false),
        ];
        for (t, want) in table {
            assert_eq!(l.reaches(t, p, e), want, "t {t}");
        }
        assert_eq!(l.first_reaching(p), 1_000 - p + 1);
        assert!(!l.reaches(999, 0, 0) && l.reaches(1_000, 0, 0));
        assert!(l.reaches(1_999, 0, 0) && !l.reaches(2_000, 0, 0));
        assert!(l.reaches(2_000, 0, 1) && !l.reaches(2_000, 0, 0));
        assert_eq!(l.first_reaching(0), 1_000);
    }

    #[test]
    fn a_window_abutting_the_lockbox_is_allowed_but_crossing_it_is_not() {
        let l = Lockbox::crypto_2026h2();
        assert!(l.check(1_700_000_000, l.start).is_ok());
        assert!(l.check(l.end, l.end + 86_400).is_ok());
        assert!(l.check(l.start, l.start + 86_400).is_err());
        assert!(l.check(l.start - 86_400, l.start + 1).is_err());
        assert!(l.check(l.start - 86_400, l.end + 86_400).is_err());
        assert!(l.contains(l.start));
        assert!(!l.contains(l.end));
    }

    #[test]
    fn dates_parse_to_the_published_boundary() {
        let l = Lockbox::parse("2026-07-01,2027-01-01").unwrap();
        assert_eq!(l, Lockbox::crypto_2026h2());
    }

    #[test]
    fn coverage_groups_rows_by_utc_month_and_counts_them() {
        let l = Lockbox::crypto_2026h2();
        let july = l.start + 3_600;
        let august = lockbox_date(2026, 8, 15);
        let outside = l.start - 86_400;
        let o = l.overlap([july, august, outside]);
        assert_eq!(o.rows, 2);
        assert_eq!(o.windows.len(), 2);
        assert_eq!(o.windows[0].rows, 1);
        assert_eq!(o.windows[1].rows, 1);
        assert_eq!(o.first_ts, july);
        assert_eq!(o.last_ts, august);
    }

    #[test]
    fn declared_check_with_a_purge_refuses_the_label_window_that_reaches_the_range() {
        let d = Declared {
            lockbox: Lockbox { start: 1_000_000, end: 2_000_000 },
            source: "store",
            also: None,
            embargo: Embargo::none(),
        };
        let purge = 7_200;
        let e = d.check_times("test split", "ts", &[1_000_000 - purge + 1], purge).unwrap_err();
        assert!(e.contains("1 row(s) whose label window reaches the declared locked test"), "{}", e);
        assert!(e.contains("label end = stamp + 7200 s"), "{}", e);
        assert!(e.contains("--exclude 'ts >= 992801 and ts < 2000000'"), "{}", e);
        assert!(d.check_times("test split", "ts", &[1_000_000 - purge - 1], purge).is_ok());
        assert!(d.check_times("test split", "ts", &[1_000_000 - purge], purge).is_ok());
        assert!(d.check_times("test split", "ts", &[1_000_000 - purge + 1], purge).is_err());
        assert!(d.check_times("test split", "ts", &[2_000_000], purge).is_ok());
        assert!(d.check_times("test split", "ts", &[1_000_000 - 1], 0).is_ok());
    }

    #[test]
    fn declared_check_refuses_the_lookback_embargo_after_the_end() {
        let d = Declared {
            lockbox: Lockbox { start: 1_000_000, end: 2_000_000 },
            source: "store",
            also: None,
            embargo: Embargo { seconds: 86_400, source: EmbargoSource::Store },
        };
        for t in [2_000_000, 2_000_000 + 86_399] {
            let e = d.check_times("training split", "ts", &[t], 7_200).unwrap_err();
            assert!(e.contains("1 row(s) whose features read the declared locked test"), "{}", e);
            assert!(e.contains("lookback embargo 86400 s after the end (declared with the data)"), "{}", e);
            assert!(e.contains("--exclude 'ts >= 992801 and ts < 2086400'"), "{}", e);
        }
        assert!(d.check_times("training split", "ts", &[2_000_000 + 86_400], 7_200).is_ok());
    }

    #[test]
    fn the_embargo_covers_the_second_range_too() {
        let d = Declared {
            lockbox: Lockbox { start: 1_000_000, end: 2_000_000 },
            source: "store",
            also: Some(Lockbox { start: 5_000_000, end: 6_000_000 }),
            embargo: Embargo { seconds: 100, source: EmbargoSource::Flag },
        };
        assert!(d.check_times("training split", "ts", &[6_000_099], 0).is_err());
        assert!(d.check_times("training split", "ts", &[6_000_100], 0).is_ok());
    }

    #[test]
    fn the_default_embargo_is_the_registry_maximum() {
        assert_eq!(crate::protocol::DEFAULT_LOCKBOX_EMBARGO_SECONDS, 10_972_800);
    }

    #[test]
    fn the_embargo_is_the_largest_declared_value_and_a_flag_only_widens_it() {
        let d = resolve_dir("embargo");
        let data = d.join("a.rcsb").to_str().unwrap().to_string();
        declare(&data, "enrich.json", &stored());
        let r = resolve(None, &data).unwrap();
        assert_eq!(r.embargo, Embargo::protocol_default());
        std::fs::write(
            format!("{}.enrich.json", data),
            format!("{{\"locked_test\":{},\"lockbox_embargo\":{{\"seconds\":86400}}}}", stored().declaration_json("t")),
        )
        .unwrap();
        std::fs::write(format!("{}.manifest.json", data), "{\"lockbox_embargo\":{\"seconds\":172800}}").unwrap();
        let r = resolve(None, &data).unwrap();
        assert_eq!(r.embargo, Embargo { seconds: 172_800, source: EmbargoSource::Store });
        assert!(declared_embargo(&data).unwrap().unwrap().0.ends_with("a.rcsb.manifest.json"));
        let e = resolve_with(None, Some("86400"), &data).unwrap_err();
        assert_eq!(e.exit, 2);
        assert!(e.message.contains("a flag may widen it, never narrow it"), "{}", e.message);
        let r = resolve_with(None, Some("172800"), &data).unwrap();
        assert_eq!(r.embargo.source, EmbargoSource::Store);
        let r = resolve_with(None, Some("200000"), &data).unwrap();
        assert_eq!(r.embargo, Embargo { seconds: 200_000, source: EmbargoSource::Flag });
        let f = r.report_fields(0, false, true);
        assert!(f.contains("\"embargo_seconds\":200000,\"embargo_source\":\"flag\""), "{}", f);
        assert_eq!(resolve_with(None, Some("x"), &data).unwrap_err().exit, 2);
        let r = resolve_with(Some("none"), Some("5"), &resolve_dir("embargo-none").join("b.csv").to_str().unwrap().to_string()).unwrap();
        assert_eq!(r.embargo.seconds, 0);
    }

    #[test]
    fn guard_refuses_rows_and_names_the_override() {
        let g = Guard::default();
        let times = [1_700_000_000, LOCKBOX_START + 10];
        let err = g.check_times("training split", &times).unwrap_err();
        assert!(err.contains("training split"));
        assert!(err.contains("lockbox"));
        let g = Guard::new(true, Some("final-2026h2".to_string()));
        let o = g.check_times("training split", &times).unwrap();
        assert_eq!(o.rows, 1);
        assert!(g.check("test window 'h2'", LOCKBOX_START, LOCKBOX_END).is_ok());
    }

    fn forward() -> Lockbox {
        Lockbox::parse("2027-01-01,2027-07-01").unwrap()
    }

    #[test]
    fn writer_guard_resolves_declared_before_the_legacy_literal() {
        let dev = [LOCKBOX_START + 10, LOCKBOX_END - 10];
        let inside = [forward().start + 5];
        let g = Guard::for_writer(Some(&forward()), None, "--locked-test", false);
        assert_eq!(g.lockbox, forward());
        assert!(g.check_times("panel base", &dev).is_ok(), "rows after the legacy box are development data");
        let err = g.check_times("panel base", &inside).unwrap_err();
        assert!(err.contains("declared lock 2027-01-01..2027-07-01 from --locked-test"), "{}", err);
        assert!(Guard::for_writer(Some(&forward()), None, "--locked-test", true).check_times("panel base", &inside).is_ok());
        assert!(g.check("archive", forward().start - 10, forward().start + 10).is_err());
        assert!(g.check("archive", LOCKBOX_START, LOCKBOX_END).is_ok());

        let legacy = Guard::for_writer(None, None, "--locked-test", false);
        assert_eq!(legacy.lockbox, Lockbox::crypto_2026h2());
        assert!(legacy.origin.is_none());
        assert!(legacy.check_times("panel base", &dev).unwrap_err().contains("(2026H2)"));
    }

    #[test]
    fn writer_guard_covers_the_second_declared_range() {
        let default = protocol_default();
        let g = Guard::for_writer(Some(&forward()), Some(&default), "store sidecar", false);
        let err = g.check_times("panel build", &[default.start + 1]).unwrap_err();
        assert!(err.contains("store sidecar") && err.contains("2025-07-01..2026-07-01"), "{}", err);
        assert!(g.check("archive", LOCKBOX_START, LOCKBOX_END).is_ok());
    }

    #[test]
    fn run_guard_reports_a_declared_lock_and_keeps_the_legacy_box_for_the_default() {
        let declared = |source| Declared { lockbox: forward(), source, also: None, embargo: Embargo::none() };
        let g = Guard::for_run(Some(&declared("store")), false);
        assert_eq!(g.lockbox, forward());
        let o = g.check_times("test split", &[forward().start + 1, 5]).unwrap();
        assert_eq!(o.rows, 1, "the declared range is read by its own check, the guard only reports");
        let g = Guard::for_run(Some(&declared("protocol_default")), false);
        assert_eq!(g.lockbox, Lockbox::crypto_2026h2());
        assert!(g.check_times("test split", &[LOCKBOX_START + 1]).is_err());
        assert_eq!(Guard::for_run(None, false).lockbox, Lockbox::crypto_2026h2());
    }

    #[test]
    fn guarded_range_is_the_declaration_or_the_legacy_box() {
        assert_eq!(guarded_range(Some(&forward())), forward());
        assert_eq!(guarded_range(None), Lockbox::crypto_2026h2());
    }

    #[test]
    fn plausible_epoch_rejects_index_and_year_columns() {
        assert!(plausible_epoch_seconds(1_600_000_000.0, 1_700_000_000.0));
        assert!(!plausible_epoch_seconds(0.0, 1_000.0));
        assert!(!plausible_epoch_seconds(2_000.0, 2_026.0));
    }

    fn resolve_dir(name: &str) -> crate::test_scratch::Scratch {
        crate::test_scratch::Scratch::new(&format!("lockbox-resolve-{name}"))
    }

    fn declare(data: &str, ext: &str, lb: &Lockbox) {
        std::fs::write(
            format!("{}.{}", data, ext),
            format!("{{\"locked_test\":{}}}", lb.declaration_json("t")),
        )
        .unwrap();
    }

    fn stored() -> Lockbox {
        Lockbox { start: lockbox_date(2024, 6, 1), end: lockbox_date(2024, 7, 1) }
    }


    fn retirement(range: Lockbox) -> crate::retire::Retirement {
        crate::retire::Retirement {
            range,
            ledger: "ledger.jsonl".to_string(),
            ledger_sha256: "ab".repeat(32),
            read_event: "event".to_string(),
            sealed_sha256: "cd".repeat(32),
            verified_reads: 1,
            utc: "2026-11-09T00:00:00Z".to_string(),
        }
    }

    #[test]
    fn retired_default_leaves_the_guard() {
        let d = resolve_dir("retired");
        let data = d.join("a.csv").to_str().unwrap().to_string();
        let flag = "2026-07-01,2027-07-01";
        let before = resolve_ranges(Some(flag), &data, None).unwrap();
        assert_eq!((before.source, before.also), (Source::FlagAndDefault, Some(protocol_default())));
        assert!(before.retired.is_none() && !before.report_fields(0, false, true).contains("retired"));

        let r = resolve_ranges(Some(flag), &data, Some(retirement(protocol_default()))).unwrap();
        assert_eq!((r.source, r.also), (Source::Flag, None));
        assert_eq!(r.range, Some(Lockbox::parse(flag).unwrap()));
        assert_eq!(r.ranges(), vec![Lockbox::parse(flag).unwrap()]);
        assert_eq!(r.sidecar_range(), r.range);
        assert_eq!(r.sidecar_also(), None);
        assert!(r.report_fields(0, false, true).ends_with(&r.retired_member()));
        assert!(r.retired_member().starts_with(",\"retired\":{\"range\":{\"start\":1751328000,\"end\":1782864000"));

        // a record that does not cover the default frees nothing
        let part = Lockbox::parse("2025-07-01,2026-01-01").unwrap();
        let e = resolve_ranges(Some(flag), &data, Some(retirement(part))).unwrap_err();
        assert_eq!(e.exit, 2);
    }

    #[test]
    fn a_retired_range_never_overlaps_a_guarded_range() {
        let d = resolve_dir("retired-overlap");
        let data = d.join("a.csv").to_str().unwrap().to_string();
        let ret = || retirement(protocol_default());
        for flag in ["2026-06-30,2027-07-01", "2025-01-01,2027-01-01", "2025-07-01,2026-07-01"] {
            let e = resolve_ranges(Some(flag), &data, Some(ret())).unwrap_err();
            assert_eq!(e.exit, 2, "{}", flag);
        }
        assert_eq!(resolve_ranges(Some("2026-07-01,2027-07-01"), &data, Some(ret())).unwrap().source, Source::Flag);
        assert_eq!(resolve_ranges(None, &data, Some(ret())).unwrap_err().exit, 2);
        assert_eq!(resolve_ranges(Some("none"), &data, Some(ret())).unwrap_err().exit, 2);
        declare(&data, "lockbox.json", &protocol_default());
        assert_eq!(resolve_ranges(Some("2025-01-01,2030-01-01"), &data, Some(ret())).unwrap_err().exit, 2);
        assert_eq!(resolve_ranges(None, &data, Some(ret())).unwrap_err().exit, 2);
    }
    #[test]
    fn resolve_flag_on_undeclared_data_adds_to_the_protocol_default() {
        let d = resolve_dir("flag");
        let data = d.join("a.csv").to_str().unwrap().to_string();
        let r = resolve(Some("2030-01-01,2030-02-01"), &data).unwrap();
        assert_eq!(r.source, Source::FlagAndDefault);
        assert_eq!(r.also, Some(protocol_default()));
        assert_eq!(r.ranges().len(), 2);
        let r = resolve(Some("2025-01-01,2027-01-01"), &data).unwrap();
        assert_eq!((r.source, r.also), (Source::Flag, None));
        let r = resolve(Some("2030-01-01,2030-02-01"), &data).unwrap();
        assert_eq!(r.range, Some(Lockbox::parse("2030-01-01,2030-02-01").unwrap()));
        assert!(r.declared_in.is_empty());
        assert_eq!(r.sidecar_range(), r.also);
        let r = resolve(Some("2025-01-01,2025-08-01"), &data).unwrap();
        let u = r.sidecar_range().unwrap();
        assert_eq!((u.start, u.end), (Lockbox::parse("2025-01-01,2025-08-01").unwrap().start, protocol_default().end));
        let e = resolve(Some("garbage"), &data).unwrap_err();
        assert_eq!(e.exit, 2);
        assert!(e.message.starts_with("--lockbox: "), "{}", e.message);
    }

    #[test]
    fn resolve_store_only_uses_the_declaration() {
        let d = resolve_dir("store");
        let data = d.join("a.rcsb").to_str().unwrap().to_string();
        declare(&data, "enrich.json", &stored());
        let r = resolve(None, &data).unwrap();
        assert_eq!(r.source, Source::Store);
        assert_eq!(r.range, Some(stored()));
        assert_eq!(r.declared_in.len(), 1);
        assert!(r.declared_in[0].0.ends_with("a.rcsb.enrich.json"));
    }

    #[test]
    fn a_stored_disjoint_pair_keeps_its_roles_in_a_derived_sidecar() {
        let first = stored();
        let second = Lockbox { start: lockbox_date(2024, 9, 1), end: lockbox_date(2024, 10, 1) };
        let store = Resolved { range: Some(first), source: Source::Store, also: Some(second), declared_in: Vec::new(), embargo: Embargo::none(), retired: None };
        assert_eq!((store.sidecar_range(), store.sidecar_also()), (Some(first), Some(second)));
        let flag = Resolved { range: Some(second), source: Source::FlagAndDefault, also: Some(first), declared_in: Vec::new(), embargo: Embargo::none(), retired: None };
        assert_eq!((flag.sidecar_range(), flag.sidecar_also()), (Some(first), Some(second)));
        let touching = Resolved { range: Some(first), source: Source::Store, also: Some(Lockbox { start: first.end, end: second.end }), declared_in: Vec::new(), embargo: Embargo::none(), retired: None };
        assert_eq!(touching.sidecar_range(), Some(Lockbox { start: first.start, end: second.end }));
        assert_eq!(touching.sidecar_also(), None);
    }

    #[test]
    fn resolve_undeclared_data_falls_back_to_the_protocol_default() {
        let d = resolve_dir("default");
        let data = d.join("a.csv").to_str().unwrap().to_string();
        for path in [data.as_str(), "-", ""] {
            let r = resolve(None, path).unwrap();
            assert_eq!(r.source, Source::ProtocolDefault);
            let l = r.range.unwrap();
            assert_eq!((l.start, l.end), (lockbox_date(2025, 7, 1), lockbox_date(2026, 7, 1)));
            assert!(r.declared_in.is_empty());
        }
    }

    #[test]
    fn resolve_none_is_the_only_opt_out_and_is_refused_over_a_declaration() {
        let d = resolve_dir("none");
        let data = d.join("a.csv").to_str().unwrap().to_string();
        let r = resolve(Some("none"), &data).unwrap();
        assert_eq!((r.source, r.range), (Source::None, None));
        assert!(r.declared().is_none());
        assert!(r.report_fields(0, false, false).contains("\"source\":\"none\""));
        declare(&data, "lockbox.json", &stored());
        let e = resolve(Some("none"), &data).unwrap_err();
        assert_eq!(e.exit, 2);
        assert!(e.message.contains("--lockbox none is refused"), "{}", e.message);
        assert!(e.message.contains("2024-06-01..2024-07-01"), "{}", e.message);
    }

    #[test]
    fn resolve_conflicting_files_are_refused_naming_both() {
        let d = resolve_dir("conflict");
        let data = d.join("a.rcsb").to_str().unwrap().to_string();
        declare(&data, "enrich.json", &stored());
        declare(&data, "lockbox.json", &Lockbox::parse("2030-01-01,2030-02-01").unwrap());
        let e = resolve(None, &data).unwrap_err();
        assert_eq!(e.exit, 3);
        assert!(e.message.contains("conflicting locked-test declarations"), "{}", e.message);
        assert!(e.message.contains("a.rcsb.lockbox.json 2030-01-01..2030-02-01"), "{}", e.message);
        assert!(e.message.contains("a.rcsb.enrich.json 2024-06-01..2024-07-01"), "{}", e.message);
        assert!(e.message.ends_with("remove the stale file"), "{}", e.message);
        assert_eq!(resolve(Some("2020-01-01,2031-01-01"), &data).unwrap_err().exit, 3);
    }

    #[test]
    fn resolve_equal_ranges_in_two_files_are_not_a_conflict() {
        let d = resolve_dir("equal");
        let data = d.join("a.rcsb").to_str().unwrap().to_string();
        declare(&data, "enrich.json", &stored());
        declare(&data, "manifest.json", &stored());
        let r = resolve(None, &data).unwrap();
        assert_eq!((r.source, r.range, r.declared_in.len()), (Source::Store, Some(stored()), 2));
    }

    #[test]
    fn resolve_a_narrowing_flag_is_refused_and_a_widening_flag_is_accepted() {
        let d = resolve_dir("narrow");
        let data = d.join("a.rcsb").to_str().unwrap().to_string();
        declare(&data, "enrich.json", &stored());
        for flag in ["2030-01-01,2030-02-01", "2024-06-05,2024-07-01", "2024-06-01,2024-06-30"] {
            let e = resolve(Some(flag), &data).unwrap_err();
            assert_eq!(e.exit, 2, "{}", flag);
            assert!(e.message.contains("does not cover the declared locked test 2024-06-01..2024-07-01"), "{}", e.message);
            assert!(e.message.contains("a.rcsb.enrich.json"), "{}", e.message);
        }
        let r = resolve(Some("2024-05-01,2024-08-01"), &data).unwrap();
        assert_eq!(r.source, Source::Flag);
        assert_eq!(r.range, Some(Lockbox::parse("2024-05-01,2024-08-01").unwrap()));
        assert_eq!(r.declared_in.len(), 1);
        let same = resolve(Some("2024-06-01,2024-07-01"), &data).unwrap();
        assert_eq!(same.source, Source::Flag);
    }

    #[test]
    fn resolve_an_unparsable_declaration_is_an_input_error() {
        let d = resolve_dir("bad");
        let data = d.join("a.rcsb").to_str().unwrap().to_string();
        std::fs::write(
            format!("{}.lockbox.json", data),
            "{\"locked_test\":{\"start\":200,\"end\":100}}",
        )
        .unwrap();
        let e = resolve(None, &data).unwrap_err();
        assert_eq!(e.exit, 3);
        assert!(e.message.contains("unreadable locked_test declaration"), "{}", e.message);
    }

    fn lockbox_date(y: i32, m: u32, d: u32) -> i64 {
        crate::ohlcv::days_from_civil(y, m, d) * 86_400
    }

    #[test]
    fn lockbox_reaches_is_exact_at_the_i64_edges() {
        let b = std::hint::black_box;
        let l = Lockbox { start: 0, end: 100 };
        assert!(l.reaches(b(-5), b(10), b(i64::MAX)), "label [-5, 5) reaches the start");
        assert!(l.reaches(b(100), b(10), b(i64::MAX)), "inside the embargo after the end");
        assert!(!l.reaches(b(-10), b(10), b(i64::MAX)));
        let first = l.first_reaching(b(i64::MAX));
        assert!(first <= 0, "{first}");
        assert_eq!(Lockbox { start: i64::MIN + 3, end: 0 }.first_reaching(b(10)), i64::MIN, "the stamp i64::MIN reaches the range");
        let mut x = 1467u64;
        let mut draw = |lo: i64, n: u64| -> i64 {
            x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            lo + ((z ^ (z >> 31)) % n) as i64
        };
        for _ in 0..1000 {
            let start = draw(-300, 600);
            let l = Lockbox { start, end: start + draw(1, 300) };
            let (t, p, e) = (draw(-700, 1400), draw(-50, 250), draw(-50, 250));
            assert_eq!(l.reaches(t, p, e), crate::intervals::reaches(l.start, l.end, t, p, e), "{l:?} t {t} purge {p} embargo {e}");
        }
    }

    #[test]
    fn resolve_refuses_an_embargo_or_a_range_outside_the_bound() {
        let max = crate::intervals::MAX_SECONDS;
        let d = resolve_dir("bound");
        let data = d.join("a.rcsb").to_str().unwrap().to_string();
        declare(&data, "enrich.json", &stored());
        let e = resolve_with(None, Some("9223372036854775807"), &data).unwrap_err();
        assert_eq!(e.exit, 2, "{}", e.message);
        assert!(e.message.contains("--lockbox-embargo") && e.message.contains("1099511627776"), "{}", e.message);
        assert_eq!(resolve_with(None, Some(&max.to_string()), &data).unwrap().embargo.seconds, max);
        std::fs::write(format!("{}.manifest.json", data), "{\"lockbox_embargo\":{\"seconds\":9223372036854775807}}").unwrap();
        let e = resolve(None, &data).unwrap_err();
        assert_eq!(e.exit, 3, "{}", e.message);
        assert!(e.message.contains("1099511627776"), "{}", e.message);
        let undeclared = resolve_dir("bound-flag").join("b.csv").to_str().unwrap().to_string();
        let e = resolve(Some("0,9223372036854775807"), &undeclared).unwrap_err();
        assert_eq!(e.exit, 2, "{}", e.message);
        assert!(e.message.contains("--lockbox") && e.message.contains("outside"), "{}", e.message);
        let far_dir = resolve_dir("bound-file");
        let far = far_dir.join("c.rcsb").to_str().unwrap().to_string();
        std::fs::write(format!("{}.lockbox.json", far), "{\"locked_test\":{\"start\":0,\"end\":9223372036854775807}}").unwrap();
        let e = resolve(None, &far).unwrap_err();
        assert_eq!(e.exit, 3, "{}", e.message);
        assert!(e.message.contains("outside"), "{}", e.message);
    }

    #[test]
    fn parse_time_accepts_the_three_forms() {
        let table: [(&str, i64); 13] = [
            ("1700000000", 1_700_000_000),
            ("-5", -5),
            ("200", 200),
            ("2030-06-01", 1_906_502_400),
            ("2030-06-01T12:30:45", 1_906_547_445),
            ("2030-06-01T12:30:45Z", 1_906_547_445),
            ("2030-06-01Z", 1_906_502_400),
            ("2028-02-29", 1_835_395_200),
            ("2000-02-29", 951_782_400),
            ("0000-02-29", -62_162_121_600),
            ("9999-12-31", 253_402_214_400),
            ("2030-06-01T00:00:00", 1_906_502_400),
            ("2030-06-01T23:59:59", 1_906_588_799),
        ];
        for (text, want) in table {
            assert_eq!(parse_time(text), Some(want), "{text}");
        }
    }

    #[test]
    fn parse_time_refuses_impossible_dates() {
        let rows = [
            "2030-06-31",
            "2030-02-29",
            "2030-02-30",
            "2100-02-29",
            "2030-13-01",
            "2030-00-10",
            "2030-06-00",
            "2030-06-01T24:00:00",
            "2030-06-01T25:00:00",
            "2030-06-01T12:60:00",
            "2030-06-01T12:00:60",
        ];
        for text in rows {
            assert_eq!(parse_time(text), None, "{text}");
        }
    }

    #[test]
    fn parse_time_refuses_loose_syntax() {
        let rows = [
            "2030-6-1",
            "2030-06-01-99",
            "2030-06-01T12:00:00:00",
            "+2030-06-01",
            "2030-+6-01",
            "30-06-01",
            "2030-06-01ZZ",
            "+5",
            "2030-06-01T12:00",
            "2030-06-01 12:00:00",
            "2030/06/01",
            "",
            "T",
        ];
        for text in rows {
            assert_eq!(parse_time(text), None, "{text:?}");
        }
    }

    #[test]
    fn parse_time_refuses_compact_dates() {
        for text in ["20300601", "19991231", "19000101", "22001231"] {
            assert_eq!(parse_time(text), None, "{text}");
        }
        for text in ["20301301", "99999999", "18991231", "22010101", "-20300601", "00000000"] {
            assert_eq!(parse_time(text), Some(text.parse::<i64>().unwrap()), "{text}");
        }
    }

    #[test]
    fn parse_time_round_trips_every_day_of_1900_to_2200() {
        let first = crate::ohlcv::days_from_civil(1900, 1, 1);
        let last = crate::ohlcv::days_from_civil(2200, 12, 31);
        let mut days = 0;
        for d in first..=last {
            let t = d * 86_400;
            assert_eq!(parse_time(&date(t)), Some(t), "day {d} {}", date(t));
            days += 1;
        }
        assert_eq!(days, 109_938);
    }

    #[test]
    fn parse_time_checked_names_the_reason() {
        let table = [
            ("2030-13-01", "month 13 is out of range"),
            ("2030-00-10", "month 0 is out of range"),
            ("2030-06-31", "day 31 is out of range for 2030-06"),
            ("2030-06-00", "day 0 is out of range for 2030-06"),
            ("2030-02-29", "day 29 is out of range for 2030-02"),
            ("2030-06-01T25:00:00", "hour 25 is out of range"),
            ("2030-06-01T12:60:00", "minute 60 is out of range"),
            ("2030-06-01T12:00:60", "second 60 is out of range"),
            ("2030-6-1", "expected YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS"),
            ("2030-06-01T12:00", "expected YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS"),
            ("20300601", "looks like a compact date; write 2030-06-01, or epoch seconds"),
            ("99999999999999999999", "epoch seconds out of range"),
        ];
        for (text, reason) in table {
            assert_eq!(parse_time_checked(text), Err(reason.to_string()), "{text}");
        }
        assert_eq!(parse_time_checked("2030-06-01"), Ok(1_906_502_400));
    }

    #[test]
    fn lockbox_parse_message_holds_the_text_and_the_reason() {
        let table = [
            ("20300601,20300901", "bad lockbox start '20300601': looks like a compact date; write 2030-06-01, or epoch seconds"),
            ("2030-06-31,2030-09-01", "bad lockbox start '2030-06-31': day 31 is out of range for 2030-06"),
            ("2030-06-01,2030-13-01", "bad lockbox end '2030-13-01': month 13 is out of range"),
            ("2030-06-01,2030-09-01T25:00:00", "bad lockbox end '2030-09-01T25:00:00': hour 25 is out of range"),
            ("2030-6-1,2030-09-01", "bad lockbox start '2030-6-1': expected YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS"),
        ];
        for (text, message) in table {
            assert_eq!(Lockbox::parse(text), Err(message.to_string()), "{text}");
        }
        assert_eq!(Lockbox::parse("200,300"), Ok(Lockbox { start: 200, end: 300 }));
        assert_eq!(Lockbox::parse("1700000000,1700003600"), Ok(Lockbox { start: 1_700_000_000, end: 1_700_003_600 }));
    }
}
