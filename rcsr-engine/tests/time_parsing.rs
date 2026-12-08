//! #130: strict ISO 8601 offsets, an explicit date-only policy and numeric
//! unit detection (s/ms/us/ns), with mixed formats refused.
//! #1544: the year has four digits and the other fields are digits only.

#[path = "common/rcsr.rs"]
mod rcsr_cmd;
#[path = "common/scratch.rs"]
mod scratch;

use rcsr::data::{self, DateOnlyPolicy, TimeSpec, TimeUnit};

fn spec() -> TimeSpec {
    TimeSpec::default()
}

fn table(csv: &str) -> data::Table {
    data::parse_table(csv).unwrap()
}

#[test]
fn iso_offsets_are_honoured_and_z_means_the_same_instant() {
    let local = data::parse_time("2024-01-02T09:30:00-05:00").unwrap();
    let utc = data::parse_time("2024-01-02T14:30:00Z").unwrap();
    assert_eq!(local, 1_704_205_800.0);
    assert_eq!(local, utc);
    // A positive offset converts the other way.
    assert_eq!(
        data::parse_time("2024-01-02T20:30:00+06:00").unwrap(),
        local
    );
    // The old bug: the wall clock alone (interpreted as UTC) is four hours off.
    assert_ne!(data::parse_time("2024-01-02T09:30:00").unwrap(), local);
}

#[test]
fn date_only_default_is_an_error_and_policies_are_explicit() {
    let t = table("t,y\n2024-01-02,1\n2024-01-03,2\n");
    let err = data::time_keys_with(&t, 0, &spec()).unwrap_err();
    assert!(err.contains("date-only") && err.contains("--date-only"), "{err}");

    let utc = data::time_keys_with(
        &t,
        0,
        &TimeSpec {
            date_only: DateOnlyPolicy::UtcMidnight,
            ..spec()
        },
    )
    .unwrap();
    assert_eq!(utc.0, vec![1_704_153_600.0, 1_704_240_000.0]);

    let close = data::time_keys_with(
        &t,
        0,
        &TimeSpec {
            date_only: DateOnlyPolicy::SessionClose,
            ..spec()
        },
    )
    .unwrap();
    assert_eq!(close.0[0] - utc.0[0], 21.0 * 3600.0);
    assert!(close.1.notes.iter().any(|n| n.contains("session-close")));
}

#[test]
fn numeric_ms_us_ns_are_detected_and_scaled_to_seconds() {
    let cases = [
        ("t,y\n1700000000,1\n1700000001,2\n", TimeUnit::Seconds, 1.0),
        ("t,y\n1700000000000,1\n1700000001000,2\n", TimeUnit::Millis, 1e-3),
        ("t,y\n1700000000000000,1\n1700000001000000,2\n", TimeUnit::Micros, 1e-6),
        (
            "t,y\n1700000000000000000,1\n1700000001000000000,2\n",
            TimeUnit::Nanos,
            1e-9,
        ),
    ];
    for (csv, unit, factor) in cases {
        let t = table(csv);
        let (keys, rep) = data::time_keys_with(&t, 0, &spec()).unwrap();
        assert_eq!(rep.unit, unit.name(), "{csv}");
        assert!((keys[0] - 1_700_000_000.0).abs() < 1e-6, "{csv}: {keys:?}");
        assert!((keys[1] - keys[0] - 1.0).abs() < 1e-6, "{csv}: {keys:?}");
        if unit != TimeUnit::Seconds {
            assert_eq!(rep.scaled_rows, 2);
            assert!(rep.notes.iter().any(|n| n.contains("scaled to seconds")));
        }
        let _ = factor;
    }
}

#[test]
fn a_column_that_mixes_units_or_formats_is_refused_with_a_row() {
    // Seconds and milliseconds in one column: no single unit fits.
    let mixed_units = table("t,y\n1700000000,1\n1700000000000,2\n");
    let err = data::time_keys_with(&mixed_units, 0, &spec()).unwrap_err();
    assert!(err.contains("fits no single epoch unit") && err.contains("--time-unit"), "{err}");

    // Explicit --time-unit resolves a column whose values look small.
    let (keys, rep) = data::time_keys_with(
        &mixed_units,
        0,
        &TimeSpec {
            unit: Some(TimeUnit::Millis),
            ..spec()
        },
    )
    .unwrap();
    assert_eq!(rep.unit, "ms");
    assert!((keys[0] - 1_700_000.0).abs() < 1e-6);

    // Unpadded and padded dates sort wrongly when treated as text; refuse.
    let mixed_dates = table("t,y\n2024-1-2T00:00:00,1\n2024-01-03T00:00:00,2\n");
    let err = data::time_keys_with(&mixed_dates, 0, &spec()).unwrap_err();
    assert!(err.contains("mixed time formats") && err.contains("data row 2"), "{err}");
}

#[test]
fn mixed_offsets_need_an_explicit_tz_and_are_then_reported() {
    let t = table("t,y\n2024-01-02T09:30:00-05:00,1\n2024-01-03T09:30:00,2\n");
    let err = data::time_keys_with(&t, 0, &spec()).unwrap_err();
    assert!(err.contains("mixes offset-bearing") && err.contains("--tz"), "{err}");

    let (keys, rep) = data::time_keys_with(
        &t,
        0,
        &TimeSpec {
            tz: Some(0),
            ..spec()
        },
    )
    .unwrap();
    assert_eq!(rep.offset_rows, 1);
    assert_eq!(keys[0], 1_704_205_800.0);
    assert_eq!(keys[1], 1_704_274_200.0);
    assert!(rep.notes.iter().any(|n| n.contains("converted")));
}

#[test]
fn dst_ambiguous_local_times_follow_the_offset_not_a_guess() {
    // 2024-11-03 01:30 occurs twice in New York. Two offsets, two instants.
    let edt = data::parse_time("2024-11-03T01:30:00-04:00").unwrap();
    let est = data::parse_time("2024-11-03T01:30:00-05:00").unwrap();
    assert_eq!(est - edt, 3600.0);
    // An offset-less value uses --tz when given; a named zone is refused
    // rather than guessed from a missing tz database.
    assert_eq!(
        data::parse_time("2024-11-03T01:30:00-05:00").unwrap(),
        1_730_615_400.0
    );
    assert!(TimeSpec::parse_tz("America/New_York")
        .unwrap_err()
        .contains("fixed offset"));
    assert_eq!(TimeSpec::parse_tz("-05:00").unwrap(), -5 * 3600);
    assert_eq!(TimeSpec::parse_tz("+0530").unwrap(), 5 * 3600 + 30 * 60);
}

#[test]
fn plain_epoch_seconds_are_bit_identical() {
    let t = table("t,y\n1700000000,1\n1700000001,2\n1700000002,3\n");
    let (keys, rep) = data::time_keys_with(&t, 0, &spec()).unwrap();
    assert_eq!(keys, vec![1_700_000_000.0, 1_700_000_001.0, 1_700_000_002.0]);
    assert_eq!(rep.unit, "s");
    assert_eq!(rep.scaled_rows, 0);
}

#[test]
fn offset_less_iso_is_reported_as_utc_not_assumed_silently() {
    let t = table("t,y\n2024-01-02T09:30:00,1\n2024-01-03T09:30:00,2\n");
    let (keys, rep) = data::time_keys_with(&t, 0, &spec()).unwrap();
    assert_eq!(keys[0], 1_704_187_800.0); // 09:30 UTC
    assert!(rep
        .notes
        .iter()
        .any(|n| n.contains("interpreted as UTC")));
    assert!(rep.text_lines().iter().any(|l| l.contains("format=iso8601")));
    assert!(rep.json().contains("\"offset_rows\":0"));
}

#[test]
fn iso_year_must_have_four_digits() {
    let accepted = [
        "24-01-02",
        "024-01-02",
        "02024-01-02",
        "+2024-01-02",
        "-2024-01-02",
        "+024-01-02",
        "01/02/03",
        "01/02/2024",
        "99999999999999-01-01",
        "9223372036854775807-01-01",
    ]
    .into_iter()
    .filter(|s| data::parse_time(s).is_some())
    .collect::<Vec<_>>();
    assert!(accepted.is_empty(), "accepted: {accepted:?}");
}

#[test]
fn iso_fields_are_digits_only() {
    let accepted = [
        "2024-+1-02",
        "2024-01-+2",
        "2024-01-02T10:00:5e0",
        "2024-01-02T10:00:inf",
        "2024-01-02T+1:00:00",
        "2024-001-02",
        "2024-01-02T100:00:00",
        "2024-01-02T10:000:00",
        "2024-01-02T10:00:123",
        "2024-01-02T10:00:5.",
    ]
    .into_iter()
    .filter(|s| data::parse_time(s).is_some())
    .collect::<Vec<_>>();
    assert!(accepted.is_empty(), "accepted: {accepted:?}");
}

#[test]
fn iso_valid_values_are_unchanged() {
    for (s, want) in [
        ("2024-01-02", 1_704_153_600.0),
        ("2024-1-2", 1_704_153_600.0),
        ("2024/01/02", 1_704_153_600.0),
        ("0000-01-01", -62_167_219_200.0),
        ("2024-01-02T10:00:00.5", 1_704_189_600.5),
        ("2024-01-02T09:30:00-05:00", 1_704_205_800.0),
        ("2024-01-02T10:00:60", 1_704_189_660.0),
    ] {
        let got = data::parse_time(s).unwrap_or_else(|| panic!("{s} refused"));
        assert_eq!(got.to_bits(), f64::to_bits(want), "{s}");
    }
}

#[test]
fn two_digit_year_column_is_refused_with_its_row() {
    let t = table("t,y\n30-01-01,1\n30-01-02,2\n");
    let err = data::time_keys_with(
        &t,
        0,
        &TimeSpec {
            date_only: DateOnlyPolicy::UtcMidnight,
            ..spec()
        },
    )
    .unwrap_err();
    assert!(err.contains("data row 1") && err.contains("four digits"), "{err}");
}

fn lock_fixture(dir: &std::path::Path, name: &str, short_year: bool) -> std::path::PathBuf {
    let mut csv = String::from("t,x,y\n");
    let mut day = 1_893_456_000_i64 / 86_400;
    for i in 0..400 {
        let (yr, mo, d) = civil_from_days(day);
        let yr = if short_year { yr % 100 } else { yr };
        let x = (i as f64 / 7.0).sin();
        csv.push_str(&format!("{yr:02}-{mo:02}-{d:02},{x},{}\n", 2.0 * x + 0.1));
        day += 1;
    }
    let path = dir.join(name);
    std::fs::write(&path, csv).unwrap();
    path
}

/// Days since 1970-01-01 to (year, month, day), proleptic Gregorian.
fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

#[test]
fn two_digit_year_column_does_not_pass_a_lock() {
    let dir = scratch::Scratch::new("iso-year-lock");
    let d4 = lock_fixture(dir.path(), "d4.csv", false);
    let d2 = lock_fixture(dir.path(), "d2.csv", true);

    let bad = rcsr_cmd::rcsr()
        .args(["--target", "y", "--vars", "x", "--cpu", "--no-dev-log", "--seed", "3", "--quiet"])
        .arg("--data")
        .arg(&d2)
        .args(["--time", "t", "--split", "temporal", "--date-only", "utc-midnight"])
        .args(["--lockbox", "2030-06-01,2030-09-01", "--eval-expr", "0"])
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&bad.stderr);
    assert!(!bad.status.success(), "{err}");
    assert!(err.contains("four digits"), "{err}");

    let ok = rcsr_cmd::rcsr()
        .args(["audit", "--target", "y", "--time", "t", "--lockbox", "2030-06-01,2030-09-01"])
        .arg("--data")
        .arg(&d4)
        .output()
        .unwrap();
    let out = String::from_utf8_lossy(&ok.stdout);
    assert!(ok.status.success(), "{}", String::from_utf8_lossy(&ok.stderr));
    assert!(out.contains("rows left out=221"), "{out}");
}
