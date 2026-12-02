//! Pure-Rust timestamp parsing and formatting.
//!
//! Replaces SPI round-trips to PostgreSQL for converting between text
//! representations and Unix-epoch microseconds.

/// Why a timestamp text was refused (FB-0480). The wording follows PostgreSQL's own
/// input functions, which the COPY handler used to disagree with: a value like
/// `2026-13-45 99:99:99` was stored as whatever the arithmetic made of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimestampError {
    /// Not the shape this parser reads: `invalid input syntax for type ...`.
    Syntax,
    /// A field outside its range (month 13, day 45, hour 99, 30 February):
    /// `date/time field value out of range`.
    OutOfRange,
    /// A zone offset outside +-15:59: `time zone displacement out of range`.
    TimeZoneOutOfRange,
}

impl TimestampError {
    /// The error text PostgreSQL gives the same input. `type_name` is the
    /// column's type as PostgreSQL spells it ("timestamp with time zone").
    pub fn message(self, input: &str, type_name: &str) -> String {
        match self {
            TimestampError::Syntax => {
                format!("invalid input syntax for type {type_name}: \"{input}\"")
            }
            TimestampError::OutOfRange => {
                format!("date/time field value out of range: \"{input}\"")
            }
            TimestampError::TimeZoneOutOfRange => {
                format!("time zone displacement out of range: \"{input}\"")
            }
        }
    }
}

/// Parse a PostgreSQL text-format timestamp/date to Unix epoch microseconds,
/// refusing what PostgreSQL's own input function refuses.
///
/// Supported formats:
/// - `"2013-07-15 10:23:45"`         — timestamp without tz (treated as UTC)
/// - `"2013-07-15 10:23:45.123456"`  — with fractional seconds
/// - `"2013-07-15 10:23:45+00"`      — timestamptz (offset hours)
/// - `"2013-07-15 10:23:45+03:30"`   — timestamptz (offset hours:minutes, or `+0330`)
/// - `"2013-07-15T10:23:45Z"`        — ISO 8601 with `Z` (also `UTC` / `GMT`)
/// - `"2013-07-15"`                  — date only (midnight UTC)
///
/// Validated as PostgreSQL does: year 1..=9999, month 1..=12, day within the
/// month (leap years included), hour <= 24 (24 only as 24:00:00), minute <= 59,
/// second <= 60, zone offset <= 15:59. Anything else the parser does not read
/// (another date layout, `infinity`, a named zone, trailing text) is a syntax
/// error, never a guess.
pub fn parse_timestamp_checked(s: &str) -> Result<i64, TimestampError> {
    let s = s.trim();
    let b = s.as_bytes();

    // YYYY-MM-DD
    if b.len() < 10
        || !all_digits(&b[..4])
        || b[4] != b'-'
        || !all_digits(&b[5..7])
        || b[7] != b'-'
        || !all_digits(&b[8..10])
    {
        return Err(TimestampError::Syntax);
    }
    let year = parse_int_fast(&b[..4]) as i32;
    let month = parse_int_fast(&b[5..7]);
    let day = parse_int_fast(&b[8..10]);
    if year < 1 || !(1..=12).contains(&month) || day < 1 || day > days_in_month(year, month) {
        return Err(TimestampError::OutOfRange);
    }
    let days = date_to_epoch_days(year, month, day);
    let date_usec = days * 86_400 * 1_000_000;

    let rest = &b[10..];
    if rest.is_empty() {
        return Ok(date_usec);
    }
    // ISO 8601 uses 'T'; PostgreSQL's own output uses a space.
    if rest[0] != b' ' && rest[0] != b'T' {
        return Err(TimestampError::Syntax);
    }
    let (time_usec, tz_offset_usec) = parse_time_and_tz_checked(&rest[1..])?;
    Ok(date_usec + time_usec - tz_offset_usec)
}

fn all_digits(b: &[u8]) -> bool {
    b.iter().all(|c| c.is_ascii_digit())
}

fn days_in_month(year: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        _ => {
            if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) {
                29
            } else {
                28
            }
        }
    }
}

/// `HH:MM:SS[.f+]` followed by an optional zone (`Z`, `UTC`, `GMT`, `+HH`,
/// `+HH:MM`, `+HHMM`, `+HH:MM:SS`, optionally after spaces). Returns
/// (microseconds since midnight, zone offset in microseconds).
fn parse_time_and_tz_checked(t: &[u8]) -> Result<(i64, i64), TimestampError> {
    if t.len() < 8
        || !all_digits(&t[..2])
        || t[2] != b':'
        || !all_digits(&t[3..5])
        || t[5] != b':'
        || !all_digits(&t[6..8])
    {
        return Err(TimestampError::Syntax);
    }
    let hours = parse_int_fast(&t[..2]) as i64;
    let minutes = parse_int_fast(&t[3..5]) as i64;
    let seconds = parse_int_fast(&t[6..8]) as i64;

    let mut i = 8;
    let mut frac_usec = 0i64;
    if t.get(i) == Some(&b'.') {
        i += 1;
        let start = i;
        while i < t.len() && t[i].is_ascii_digit() {
            i += 1;
        }
        if i == start {
            return Err(TimestampError::Syntax);
        }
        frac_usec = parse_fractional_usec(&t[start..i]);
    }

    if hours > 24 || minutes > 59 || seconds > 60 {
        return Err(TimestampError::OutOfRange);
    }
    let time_usec = hours * 3_600_000_000 + minutes * 60_000_000 + seconds * 1_000_000 + frac_usec;
    // 24:00:00 is the end of the day; nothing may follow it.
    if time_usec > 86_400_000_000 {
        return Err(TimestampError::OutOfRange);
    }

    let mut rest = &t[i..];
    while rest.first() == Some(&b' ') {
        rest = &rest[1..];
    }
    if rest.is_empty() {
        return Ok((time_usec, 0));
    }
    if matches!(rest, b"Z" | b"z" | b"UTC" | b"GMT") {
        return Ok((time_usec, 0));
    }
    let sign: i64 = match rest[0] {
        b'+' => 1,
        b'-' => -1,
        _ => return Err(TimestampError::Syntax),
    };
    let z = &rest[1..];
    // HH, HH:MM, HHMM, HH:MM:SS
    let (zh, zm, zs) = match z.len() {
        2 if all_digits(z) => (&z[..2], &b"00"[..], &b"00"[..]),
        4 if all_digits(z) => (&z[..2], &z[2..4], &b"00"[..]),
        5 if all_digits(&z[..2]) && z[2] == b':' && all_digits(&z[3..5]) => {
            (&z[..2], &z[3..5], &b"00"[..])
        }
        8 if all_digits(&z[..2])
            && z[2] == b':'
            && all_digits(&z[3..5])
            && z[5] == b':'
            && all_digits(&z[6..8]) =>
        {
            (&z[..2], &z[3..5], &z[6..8])
        }
        _ => return Err(TimestampError::Syntax),
    };
    let (zh, zm, zs) = (
        parse_int_fast(zh) as i64,
        parse_int_fast(zm) as i64,
        parse_int_fast(zs) as i64,
    );
    if zh > 15 || zm > 59 || zs > 59 {
        return Err(TimestampError::TimeZoneOutOfRange);
    }
    let offset = sign * (zh * 3_600_000_000 + zm * 60_000_000 + zs * 1_000_000);
    Ok((time_usec, offset))
}

/// Test-only convenience: the value of a text that is meant to be valid.
#[cfg(any(test, feature = "pg_test"))]
pub fn parse_timestamp_to_usec(s: &str) -> i64 {
    parse_timestamp_checked(s).unwrap_or_else(|e| panic!("{}", e.message(s, "timestamp")))
}

/// Format Unix epoch microseconds as `"YYYY-MM-DD HH:MM:SS[.ffffff]+00"`.
pub fn usec_to_timestamp_string(usec: i64) -> String {
    let (negative, abs_usec) = if usec < 0 {
        (true, (-usec) as u64)
    } else {
        (false, usec as u64)
    };

    let total_secs = (abs_usec / 1_000_000) as i64;
    let frac_usec = (abs_usec % 1_000_000) as u32;

    let (total_secs, frac_usec) = if negative {
        if frac_usec > 0 {
            (-(total_secs + 1), 1_000_000 - frac_usec)
        } else {
            (-total_secs, 0)
        }
    } else {
        (total_secs, frac_usec)
    };

    let day_secs = total_secs.rem_euclid(86_400);
    let days = (total_secs - day_secs) / 86_400;

    let hours = day_secs / 3600;
    let minutes = (day_secs % 3600) / 60;
    let seconds = day_secs % 60;

    let (year, month, day) = epoch_days_to_date(days);

    if frac_usec > 0 {
        // Trim trailing zeros from fractional part
        let frac_str = format!("{:06}", frac_usec);
        let trimmed = frac_str.trim_end_matches('0');
        format!(
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02}.{}+00",
            year, month, day, hours, minutes, seconds, trimmed
        )
    } else {
        format!(
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02}+00",
            year, month, day, hours, minutes, seconds
        )
    }
}

/// Format Unix epoch microseconds as `"YYYY-MM-DD"`.
pub fn usec_to_date_string(usec: i64) -> String {
    // For dates we just need the day portion
    let total_secs = if usec >= 0 {
        usec / 1_000_000
    } else {
        // For negative values, floor division
        (usec - 999_999) / 1_000_000
    };
    let days = if total_secs >= 0 {
        total_secs / 86_400
    } else {
        (total_secs - 86_399) / 86_400
    };
    let (year, month, day) = epoch_days_to_date(days);
    format!("{:04}-{:02}-{:02}", year, month, day)
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Parse fractional seconds digits into microseconds.
/// Input is the digits after the decimal point (up to 6 significant).
fn parse_fractional_usec(digits: &[u8]) -> i64 {
    // Pad/truncate to exactly 6 digits to get microseconds
    let mut buf = [b'0'; 6];
    let len = digits.len().min(6);
    buf[..len].copy_from_slice(&digits[..len]);
    let mut result: i64 = 0;
    for &d in &buf {
        result = result * 10 + (d - b'0') as i64;
    }
    result
}

/// Fast integer parse from ASCII digit bytes (no bounds checking beyond debug).
fn parse_int_fast(bytes: &[u8]) -> u32 {
    let mut result: u32 = 0;
    for &b in bytes {
        result = result * 10 + (b - b'0') as u32;
    }
    result
}

/// Convert a Gregorian date to days since Unix epoch (1970-01-01 = day 0).
fn date_to_epoch_days(year: i32, month: u32, day: u32) -> i64 {
    // Algorithm from Howard Hinnant's date library (public domain).
    // Shifts March to month 0 so the leap day falls at end of "year".
    let y = if month <= 2 { year - 1 } else { year } as i64;
    let m = if month <= 2 { month + 9 } else { month - 3 } as i64;
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64; // year of era [0, 399]
    let doy = (153 * m as u64 + 2) / 5 + day as u64 - 1; // day of year [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // day of era [0, 146096]
    era * 146097 + doe as i64 - 719468 // days since 1970-01-01
}

/// Convert days since Unix epoch to (year, month, day).
fn epoch_days_to_date(days: i64) -> (i32, u32, u32) {
    // Inverse of date_to_epoch_days — Howard Hinnant's algorithm.
    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64; // day of era [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = if m <= 2 { y + 1 } else { y } as i32;
    (y, m, d)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(any(test, feature = "pg_test"))]
#[pgrx::pg_schema]
mod tests {
    use super::*;
    #[cfg(any(test, feature = "pg_test"))]
    use pgrx::prelude::*;

    #[test]
    fn test_date_only() {
        // 2013-07-15 midnight UTC
        let usec = parse_timestamp_to_usec("2013-07-15");
        // 2013-07-15 00:00:00 UTC in epoch seconds: 1373846400
        assert_eq!(usec, 1_373_846_400_000_000);
    }

    #[test]
    fn test_timestamp_no_tz() {
        let usec = parse_timestamp_to_usec("2013-07-15 10:23:45");
        // 1373846400 + 10*3600 + 23*60 + 45 = 1373846400 + 37425 = 1373883825
        assert_eq!(usec, 1_373_883_825_000_000);
    }

    #[test]
    fn test_timestamp_with_frac() {
        let usec = parse_timestamp_to_usec("2013-07-15 10:23:45.123456");
        assert_eq!(usec, 1_373_883_825_123_456);
    }

    #[test]
    fn test_timestamp_with_tz_plus00() {
        let usec = parse_timestamp_to_usec("2013-07-15 10:23:45+00");
        assert_eq!(usec, 1_373_883_825_000_000);
    }

    #[test]
    fn test_timestamp_with_tz_plus03() {
        // +03 means local time is 3 hours ahead of UTC, so UTC = local - 3h
        let usec = parse_timestamp_to_usec("2013-07-15 10:23:45+03");
        assert_eq!(usec, 1_373_883_825_000_000 - 3 * 3_600_000_000);
    }

    #[test]
    fn test_timestamp_with_tz_minus05() {
        let usec = parse_timestamp_to_usec("2013-07-15 10:23:45-05");
        assert_eq!(usec, 1_373_883_825_000_000 + 5 * 3_600_000_000);
    }

    #[test]
    fn test_timestamp_with_tz_plus0530() {
        let usec = parse_timestamp_to_usec("2013-07-15 10:23:45+05:30");
        assert_eq!(
            usec,
            1_373_883_825_000_000 - 5 * 3_600_000_000 - 30 * 60_000_000
        );
    }

    #[test]
    fn test_epoch() {
        let usec = parse_timestamp_to_usec("1970-01-01 00:00:00");
        assert_eq!(usec, 0);
    }

    #[test]
    fn test_leap_year_feb29() {
        let usec = parse_timestamp_to_usec("2000-02-29");
        // 2000-02-29 00:00:00 UTC = 951782400 seconds
        assert_eq!(usec, 951_782_400_000_000);
    }

    #[test]
    fn test_leap_year_2024() {
        let usec = parse_timestamp_to_usec("2024-02-29 12:00:00");
        // 2024-02-29 12:00:00 UTC = 1709208000 seconds
        assert_eq!(usec, 1_709_208_000_000_000);
    }

    // FB-0480: the checked parser refuses what PostgreSQL's input functions refuse.

    #[test]
    fn checked_refuses_fields_out_of_range() {
        for bad in [
            "2026-13-45 99:99:99",
            "2026-13-01",
            "2026-00-10",
            "2026-09-31",
            "2026-09-00",
            "2026-02-30",
            "2025-02-29",
            "1900-02-29", // a century that is not a leap year
            "0000-01-01",
            "2026-09-05 25:00:00",
            "2026-09-05 24:00:01",
            "2026-09-05 24:30:00",
            "2026-09-05 10:60:00",
            "2026-09-05 10:00:61",
        ] {
            assert_eq!(
                parse_timestamp_checked(bad),
                Err(TimestampError::OutOfRange),
                "{bad}"
            );
        }
        for bad in [
            "2026-09-05 10:00:00+16",
            "2026-09-05 10:00:00-15:60",
            "2026-09-05 10:00:00+10:30:60",
        ] {
            assert_eq!(
                parse_timestamp_checked(bad),
                Err(TimestampError::TimeZoneOutOfRange),
                "{bad}"
            );
        }
    }

    #[test]
    fn checked_refuses_text_it_does_not_read() {
        for bad in [
            "",
            "NOT-A-TIMESTAMP",
            "infinity",
            "-infinity",
            "2026/09/05 10:00:00",
            "26-09-05 10:00:00",
            "2026-09-05x",
            "2026-09-05 10:00",
            "2026-09-05 10:00:00.",
            "2026-09-05 10:00:00 America/Sao_Paulo",
            "2026-09-05 10:00:00+3",
            "2026-09-05 10:00:00+03:3",
            "2026-09-05 10:00:00Zx",
            "2026-09-05 1x:00:00",
        ] {
            assert_eq!(
                parse_timestamp_checked(bad),
                Err(TimestampError::Syntax),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn checked_reads_what_postgres_prints_and_what_it_accepts() {
        let base = 1_373_883_825_000_000; // 2013-07-15 10:23:45 UTC
        assert_eq!(parse_timestamp_checked("2013-07-15 10:23:45"), Ok(base));
        assert_eq!(parse_timestamp_checked("  2013-07-15 10:23:45  "), Ok(base));
        assert_eq!(parse_timestamp_checked("2013-07-15T10:23:45Z"), Ok(base));
        assert_eq!(parse_timestamp_checked("2013-07-15 10:23:45 UTC"), Ok(base));
        assert_eq!(parse_timestamp_checked("2013-07-15 10:23:45+00"), Ok(base));
        assert_eq!(
            parse_timestamp_checked("2013-07-15 10:23:45 +03"),
            Ok(base - 3 * 3_600_000_000)
        );
        assert_eq!(
            parse_timestamp_checked("2013-07-15 10:23:45+0530"),
            Ok(base - 19_800_000_000)
        );
        assert_eq!(
            parse_timestamp_checked("2013-07-15 10:23:45-03:30"),
            Ok(base + 12_600_000_000)
        );
        assert_eq!(
            parse_timestamp_checked("2013-07-15 10:23:45+15:59"),
            Ok(base - 57_540_000_000)
        );
        // fractional digits beyond a microsecond are cut, as before
        assert_eq!(
            parse_timestamp_checked("2013-07-15 10:23:45.1234567"),
            Ok(base + 123_456)
        );
        // 24:00:00 is the end of the day; :60 is the leap second PostgreSQL carries over
        assert_eq!(
            parse_timestamp_checked("2013-07-15 24:00:00"),
            Ok(1_373_846_400_000_000 + 86_400_000_000)
        );
        assert_eq!(
            parse_timestamp_checked("2013-07-15 23:59:60"),
            Ok(1_373_846_400_000_000 + 86_400_000_000)
        );
        // leap days
        assert_eq!(
            parse_timestamp_checked("2000-02-29"),
            Ok(951_782_400_000_000)
        );
        assert_eq!(
            parse_timestamp_checked("2024-02-29 12:00:00"),
            Ok(1_709_208_000_000_000)
        );
        assert_eq!(
            parse_timestamp_checked("9999-12-31 23:59:59"),
            Ok(253_402_300_799_000_000)
        );
    }

    #[test]
    fn the_message_is_the_one_postgres_gives() {
        assert_eq!(
            TimestampError::OutOfRange.message("2026-13-45 99:99:99", "timestamp"),
            "date/time field value out of range: \"2026-13-45 99:99:99\""
        );
        assert_eq!(
            TimestampError::Syntax.message("infinity", "timestamp with time zone"),
            "invalid input syntax for type timestamp with time zone: \"infinity\""
        );
        assert_eq!(
            TimestampError::TimeZoneOutOfRange.message("2026-09-05 10:00:00+16", "date"),
            "time zone displacement out of range: \"2026-09-05 10:00:00+16\""
        );
    }

    #[test]
    fn test_before_epoch() {
        let usec = parse_timestamp_to_usec("1969-12-31 23:59:59");
        assert_eq!(usec, -1_000_000);
    }

    #[test]
    fn test_usec_to_timestamp_roundtrip() {
        let cases = [
            "2013-07-15 10:23:45+00",
            "1970-01-01 00:00:00+00",
            "2024-02-29 12:00:00+00",
        ];
        for ts in &cases {
            let usec = parse_timestamp_to_usec(ts);
            let back = usec_to_timestamp_string(usec);
            assert_eq!(&back, ts, "roundtrip failed for {}", ts);
        }
    }

    #[test]
    fn test_usec_to_timestamp_with_frac() {
        let usec = 1_373_883_825_123_456i64;
        let s = usec_to_timestamp_string(usec);
        assert_eq!(s, "2013-07-15 10:23:45.123456+00");
    }

    #[test]
    fn test_usec_to_timestamp_frac_trailing_zeros() {
        let usec = 1_373_883_825_100_000i64;
        let s = usec_to_timestamp_string(usec);
        assert_eq!(s, "2013-07-15 10:23:45.1+00");
    }

    #[test]
    fn test_usec_to_date_string() {
        let usec = 1_373_883_825_000_000i64;
        let s = usec_to_date_string(usec);
        assert_eq!(s, "2013-07-15");
    }

    #[test]
    fn test_usec_to_date_string_epoch() {
        assert_eq!(usec_to_date_string(0), "1970-01-01");
    }

    #[test]
    fn test_date_roundtrip() {
        let cases = ["2013-07-15", "1970-01-01", "2024-02-29", "2000-01-01"];
        for d in &cases {
            let usec = parse_timestamp_to_usec(d);
            let back = usec_to_date_string(usec);
            assert_eq!(&back, d, "date roundtrip failed for {}", d);
        }
    }

    #[test]
    fn test_before_epoch_formatting() {
        let usec = parse_timestamp_to_usec("1969-12-31 23:59:59");
        let s = usec_to_timestamp_string(usec);
        assert_eq!(s, "1969-12-31 23:59:59+00");
    }

    #[test]
    fn test_fractional_second_variants() {
        // .1 = 100000 usec
        assert_eq!(
            parse_timestamp_to_usec("2020-01-01 00:00:00.1"),
            parse_timestamp_to_usec("2020-01-01 00:00:00") + 100_000
        );
        // .12 = 120000 usec
        assert_eq!(
            parse_timestamp_to_usec("2020-01-01 00:00:00.12"),
            parse_timestamp_to_usec("2020-01-01 00:00:00") + 120_000
        );
        // .123 = 123000 usec
        assert_eq!(
            parse_timestamp_to_usec("2020-01-01 00:00:00.123"),
            parse_timestamp_to_usec("2020-01-01 00:00:00") + 123_000
        );
    }

    /// Validate our pure-Rust parser against PostgreSQL's EXTRACT(EPOCH FROM ...).
    #[pg_test]
    fn test_parse_matches_pg() {
        use pgrx::prelude::*;
        let test_values = vec![
            "2013-07-15 10:23:45",
            "2013-07-15 10:23:45.123456",
            "2000-02-29 00:00:00",
            "2024-12-31 23:59:59.999999",
            "1970-01-01 00:00:00",
            "2020-06-15 12:30:45.5",
            "1999-01-01 00:00:00",
        ];

        for ts in &test_values {
            let our_usec = parse_timestamp_to_usec(ts);
            let pg_usec = Spi::get_one_with_args::<i64>(
                "SELECT (EXTRACT(EPOCH FROM $1::timestamptz) * 1000000)::int8",
                &[(*ts).into()],
            )
            .expect("pg query failed")
            .unwrap();
            assert_eq!(
                our_usec, pg_usec,
                "Mismatch for '{}': ours={}, pg={}",
                ts, our_usec, pg_usec
            );
        }
    }

    /// Validate our formatting against PG's to_char output.
    #[pg_test]
    fn test_format_matches_pg() {
        use pgrx::prelude::*;
        let test_usec_values: Vec<i64> = vec![
            0,
            1_373_883_825_000_000,
            1_373_883_825_123_456,
            951_782_400_000_000,
        ];

        for usec in &test_usec_values {
            let our_str = usec_to_timestamp_string(*usec);
            // Parse our output back through PG and compare epoch
            let pg_usec = Spi::get_one_with_args::<i64>(
                "SELECT (EXTRACT(EPOCH FROM $1::timestamptz) * 1000000)::int8",
                &[our_str.as_str().into()],
            )
            .expect("pg query failed")
            .unwrap();
            assert_eq!(
                *usec, pg_usec,
                "Format roundtrip mismatch for usec={}: formatted='{}', pg_epoch={}",
                usec, our_str, pg_usec
            );
        }
    }
}
