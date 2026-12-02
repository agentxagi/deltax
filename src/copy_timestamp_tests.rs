//! `COPY ... FORMAT deltax_compress_csv` refuses a timestamp PostgreSQL refuses (FB-0480,
//! found in the review of agentxagi/deltax#16, 2026-12-02).
//!
//! The parser behind the compressed COPY did no validation: `2026-13-45 99:99:99` was
//! read as month 13, day 45, 99 h 99 min 99 s and stored as whatever the date arithmetic
//! made of it (a day in 2027 for the time-of-day overflow), where PostgreSQL's own COPY says
//! `date/time field value out of range`. Text the parser does not read at all (another
//! layout, `infinity`) went the same way. Now every timestamp/date column, the
//! partition column included, goes through the checked parser and the COPY fails
//! with PostgreSQL's message, writing nothing.

#[pgrx::pg_schema]
mod tests {
    use pgrx::prelude::*;

    fn run(sql: &str) {
        Spi::run(sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }

    fn one_text(sql: &str) -> String {
        Spi::get_one::<String>(sql)
            .unwrap_or_else(|e| panic!("{sql}: {e}"))
            .unwrap_or_else(|| "<null>".to_string())
    }

    /// What running `sql` ends with: "ok", or the error message.
    fn outcome(sql: &str) -> String {
        run(
            "CREATE OR REPLACE FUNCTION pg_temp.try(q text) RETURNS text LANGUAGE plpgsql AS $f$
             BEGIN EXECUTE q; RETURN 'ok'; EXCEPTION WHEN OTHERS THEN RETURN SQLERRM; END $f$",
        );
        Spi::get_one_with_args::<String>("SELECT pg_temp.try($1)", &[sql.into()])
            .unwrap_or_else(|e| panic!("{sql}: {e}"))
            .unwrap_or_else(|| "<null>".to_string())
    }

    /// A deltax table with the partition column `created_at`, another timestamptz
    /// column `seen_at`, a `timestamp` column `local_at` and a `date` column `d`,
    /// the 2026-09-03 partition closed (mock_now moved past it), so COPY may write
    /// it compressed.
    fn setup() {
        run("SET LOCAL pg_deltax.mock_now = '2026-09-10'");
        run("CREATE TABLE ts_events (
                 id bigint NOT NULL, created_at timestamptz NOT NULL, seen_at timestamptz,
                 local_at timestamp, d date, PRIMARY KEY (id, created_at))");
        run("SELECT deltax.deltax_create_table('ts_events', 'created_at', '30 days'::interval, 0)");
        run(
            "SELECT deltax.deltax_enable_compression('ts_events', order_by => ARRAY['created_at'])",
        );
        run("SET LOCAL pg_deltax.mock_now = '2026-10-17'");
    }

    fn file_with(name: &str, csv: &str) -> String {
        let path = format!("/tmp/pg_deltax_fb0480_{}_{}.csv", name, std::process::id());
        std::fs::write(&path, csv).unwrap();
        path
    }

    /// `COPY` of one row whose column `col` (0 = created_at, 1 = seen_at, 2 = local_at, 3 = d)
    /// is `value`, the others valid; the outcome and the number of rows left.
    fn copy_one(value: &str, col: usize) -> (String, String) {
        let mut f = [
            "2026-09-05 10:00:00+00",
            "2026-09-05 10:00:00+00",
            "2026-09-05 10:00:00",
            "2026-09-05",
        ];
        f[col] = value;
        let path = file_with("one", &format!("1,{},{},{},{}\n", f[0], f[1], f[2], f[3]));
        let result = outcome(&format!(
            "COPY ts_events (id, created_at, seen_at, local_at, d) FROM '{path}' WITH (FORMAT deltax_compress_csv)"
        ));
        let _ = std::fs::remove_file(&path);
        (result, one_text("SELECT count(*)::text FROM ts_events"))
    }

    /// The value of the report: `2026-13-45 99:99:99` in any timestamp column is refused as
    /// PostgreSQL refuses it, and nothing is written. Red before the fix: the COPY succeeded
    /// and stored a timestamp in 2027.
    #[pg_test]
    fn an_impossible_timestamp_is_refused_in_every_timestamp_column() {
        setup();
        for (col, name) in [(0, "created_at"), (1, "seen_at"), (2, "local_at")] {
            let (result, rows) = copy_one("2026-13-45 99:99:99", col);
            assert!(
                result.contains("date/time field value out of range: \"2026-13-45 99:99:99\""),
                "{name}: {result}"
            );
            assert_eq!(rows, "0", "{name}: nothing is written");
        }
        let (result, rows) = copy_one("2026-13-45", 3);
        assert!(
            result.contains("date/time field value out of range: \"2026-13-45\""),
            "d: {result}"
        );
        assert_eq!(rows, "0");
    }

    /// Every field has its own range; none is let through.
    #[pg_test]
    fn each_field_out_of_range_is_refused() {
        setup();
        for bad in [
            "2026-13-01 10:00:00+00", // month
            "2026-00-10 10:00:00+00", // month 0
            "2026-09-31 10:00:00+00", // day past the month
            "2026-09-00 10:00:00+00", // day 0
            "2025-02-29 10:00:00+00", // not a leap year
            "2026-09-05 25:00:00+00", // hour
            "2026-09-05 24:00:01+00", // past 24:00:00
            "2026-09-05 24:30:00+00",
            "2026-09-05 10:60:00+00", // minute
            "2026-09-05 10:00:61+00", // second
            "0000-09-05 10:00:00+00", // year 0
        ] {
            let (result, rows) = copy_one(bad, 1);
            assert!(
                result.contains(&format!("date/time field value out of range: \"{bad}\"")),
                "{bad}: {result}"
            );
            assert_eq!(rows, "0", "{bad}");
        }
        let (result, rows) = copy_one("2026-09-05 10:00:00+16", 1);
        assert!(
            result.contains("time zone displacement out of range: \"2026-09-05 10:00:00+16\""),
            "{result}"
        );
        assert_eq!(rows, "0");
    }

    /// Text the parser does not read is a syntax error, with PostgreSQL's wording, not a guess.
    #[pg_test]
    fn text_that_is_not_a_timestamp_is_a_syntax_error() {
        setup();
        for bad in [
            "NOT-A-TIMESTAMP",
            "2026-09-05 10:00",
            "2026/09/05 10:00:00",
            "infinity",
            "2026-09-05 10:00:00 America/Sao_Paulo",
            "26-09-05 10:00:00",
        ] {
            let (result, rows) = copy_one(bad, 1);
            assert!(
                result.contains(&format!(
                    "invalid input syntax for type timestamp with time zone: \"{bad}\""
                )),
                "{bad:?}: {result}"
            );
            assert_eq!(rows, "0", "{bad:?}");
        }
        let (result, _) = copy_one("2026-09-05 10:00", 2);
        assert!(
            result.contains("invalid input syntax for type timestamp:"),
            "{result}"
        );
        let (result, _) = copy_one("2026-09-05x", 3);
        assert!(
            result.contains("invalid input syntax for type date:"),
            "{result}"
        );
    }

    /// The boundary is not tightened: what PostgreSQL accepts and the parser reads is stored
    /// with the right instant (24:00:00, a leap second, 29 February, offsets in the three
    /// forms, `T` and `Z`).
    #[pg_test]
    fn valid_timestamps_are_still_stored_exactly() {
        setup();
        let path = file_with(
            "valid",
            "1,2026-09-05 10:00:00+00,2026-09-05 10:00:00.123456+00,2026-09-05 10:00:00,2026-09-05\n\
             2,2026-09-05 24:00:00+00,2026-09-05T10:00:00Z,2026-09-05 23:59:60,2026-09-06\n\
             3,2026-09-05 10:00:00+00,2026-09-05 10:00:00-03:30,2026-09-05 10:00:00.5,2026-09-05\n\
             4,2026-09-05 10:00:00+00,2026-09-05 10:00:00+0530,2026-09-05 00:00:00,2026-09-05\n\
             5,2026-09-05 10:00:00+00,2026-09-05 10:00:00+03,2026-09-05 12:34:56,2026-09-05\n\
             6,2026-09-05 10:00:00+00,2026-09-05 10:00:00 UTC,2026-09-05 12:34:56,2026-09-05\n",
        );
        run(&format!(
            "COPY ts_events (id, created_at, seen_at, local_at, d) FROM '{path}' WITH (FORMAT deltax_compress_csv)"
        ));
        let _ = std::fs::remove_file(&path);
        run("SET LOCAL TIME ZONE 'UTC'");
        let got = one_text(
            "SELECT string_agg(created_at::text || '|' || seen_at::text || '|' || local_at::text || '|' || d::text, E'\\n' ORDER BY id)
               FROM ts_events",
        );
        assert_eq!(
            got,
            "2026-09-05 10:00:00+00|2026-09-05 10:00:00.123456+00|2026-09-05 10:00:00|2026-09-05\n\
             2026-09-06 00:00:00+00|2026-09-05 10:00:00+00|2026-09-06 00:00:00|2026-09-06\n\
             2026-09-05 10:00:00+00|2026-09-05 13:30:00+00|2026-09-05 10:00:00.5|2026-09-05\n\
             2026-09-05 10:00:00+00|2026-09-05 04:30:00+00|2026-09-05 00:00:00|2026-09-05\n\
             2026-09-05 10:00:00+00|2026-09-05 07:00:00+00|2026-09-05 12:34:56|2026-09-05\n\
             2026-09-05 10:00:00+00|2026-09-05 10:00:00+00|2026-09-05 12:34:56|2026-09-05"
        );
    }

    /// A bad row among good ones fails the whole COPY, and nothing of it is written
    /// (the table is read back through the decompressed path: no half-written partition).
    #[pg_test]
    fn one_bad_row_among_good_ones_writes_nothing() {
        setup();
        let path = file_with(
            "mixed",
            "1,2026-09-05 10:00:00+00,2026-09-05 10:00:00+00,2026-09-05 10:00:00,2026-09-05\n\
             2,2026-09-05 11:00:00+00,2026-13-45 99:99:99,2026-09-05 10:00:00,2026-09-05\n\
             3,2026-09-05 12:00:00+00,2026-09-05 10:00:00+00,2026-09-05 10:00:00,2026-09-05\n",
        );
        let result = outcome(&format!(
            "COPY ts_events (id, created_at, seen_at, local_at, d) FROM '{path}' WITH (FORMAT deltax_compress_csv)"
        ));
        let _ = std::fs::remove_file(&path);
        assert!(
            result.contains("date/time field value out of range: \"2026-13-45 99:99:99\""),
            "{result}"
        );
        assert_eq!(one_text("SELECT count(*)::text FROM ts_events"), "0");
    }
}
