//! `COPY ... FORMAT deltax_compress[_csv]` refuses a timestamp PostgreSQL refuses (FB-0480,
//! found in the review of agentxagi/deltax#16, 2026-12-02), and reads each column as its type is read.
//!
//! The parser behind the compressed COPY did no validation: `2026-13-45 99:99:99` was
//! read as month 13, day 45, 99 h 99 min 99 s and stored as whatever the date arithmetic
//! made of it (a day in 2027 for the time-of-day overflow), where PostgreSQL's own COPY says
//! `date/time field value out of range`. Text the parser does not read at all (another
//! layout, `infinity`) went the same way. Now every timestamp/date column, the
//! partition column included, goes through the checked parser and the COPY fails
//! with PostgreSQL's message, writing nothing.
//!
//! The COPY has four routes to the parser, each with its own call: the CSV format (the legacy reader,
//! `deltax_compress_csv`), and the text format from a file, which is parallel (the workers, `parse_lines_worker`),
//! whose last line without a newline is the main thread's (`handle_trailing_line`), or sequential
//! (`pg_deltax.parallel_workers = 1`). Every test runs through all four.
//!
//! Review of #18: a `timestamp` column drops the zone and a `date` column drops the time and the zone, as
//! PostgreSQL's input does (the first version applied the zone to both); and what the base parser read right and
//! PostgreSQL accepts (`utc`, `zulu`, `2026/09/05`, `2026-9-5`, a time without seconds) is read again.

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

    /// The four routes of the COPY to the timestamp parser.
    #[derive(Clone, Copy, Debug)]
    enum Route {
        /// FORMAT deltax_compress_csv: the legacy reader (copy.rs, `handle_copy_from_legacy`).
        Csv,
        /// FORMAT deltax_compress from a file, parallel: the workers (`parse_lines_worker`).
        TextParallel,
        /// The same, the last line without a newline: the main thread's trailing line (`handle_trailing_line`).
        TextParallelNoEol,
        /// The same with one worker: `handle_copy_from_file_sequential`.
        TextSequential,
    }
    const ROUTES: [Route; 4] = [
        Route::Csv,
        Route::TextParallel,
        Route::TextParallelNoEol,
        Route::TextSequential,
    ];

    impl Route {
        fn format(self) -> &'static str {
            match self {
                Route::Csv => "deltax_compress_csv",
                _ => "deltax_compress",
            }
        }
        fn workers(self) -> &'static str {
            match self {
                Route::TextSequential => "1",
                _ => "2",
            }
        }
        /// The file's text for `rows` (each a list of fields).
        fn file(self, rows: &[Vec<String>]) -> String {
            let sep = if matches!(self, Route::Csv) {
                ","
            } else {
                "\t"
            };
            let mut out: Vec<String> = rows.iter().map(|r| r.join(sep)).collect();
            let last = out.pop().unwrap_or_default();
            let mut text = out.iter().map(|l| format!("{l}\n")).collect::<String>();
            text.push_str(&last);
            if !matches!(self, Route::TextParallelNoEol) {
                text.push('\n');
            }
            text
        }
    }

    /// A table with the partition column `created_at timestamptz`, another `seen_at timestamptz`, `local_at
    /// timestamp` and `d date`, the 2026-09-03 partition closed (mock_now moved past it), so COPY may write it
    /// compressed. `name` keeps the routes apart: a COPY that succeeds compresses the partition for good.
    fn setup(name: &str) {
        run("SET LOCAL pg_deltax.mock_now = '2026-09-10'");
        run(&format!(
            "CREATE TABLE {name} (
                 id bigint NOT NULL, created_at timestamptz NOT NULL, seen_at timestamptz,
                 local_at timestamp, d date, PRIMARY KEY (id, created_at))"
        ));
        run(&format!(
            "SELECT deltax.deltax_create_table('{name}', 'created_at', '30 days'::interval, 0)"
        ));
        run(&format!(
            "SELECT deltax.deltax_enable_compression('{name}', order_by => ARRAY['created_at'])"
        ));
        run("SET LOCAL pg_deltax.mock_now = '2026-10-17'");
    }

    fn file_with(name: &str, text: &str) -> String {
        let path = format!("/tmp/pg_deltax_fb0480_{}_{}.dat", name, std::process::id());
        std::fs::write(&path, text).unwrap();
        path
    }

    fn row(id: i64, f: [&str; 4]) -> Vec<String> {
        let mut r = vec![id.to_string()];
        r.extend(f.iter().map(|s| s.to_string()));
        r
    }

    /// COPY of `rows` into `table` through `route`: the outcome, the rows left.
    fn copy(route: Route, table: &str, rows: &[Vec<String>]) -> (String, String) {
        run(&format!(
            "SET LOCAL pg_deltax.parallel_workers = {}",
            route.workers()
        ));
        let path = file_with(table, &route.file(rows));
        let result = outcome(&format!(
            "COPY {table} (id, created_at, seen_at, local_at, d) FROM '{path}' WITH (FORMAT {})",
            route.format()
        ));
        let _ = std::fs::remove_file(&path);
        (
            result,
            one_text(&format!("SELECT count(*)::text FROM {table}")),
        )
    }

    /// One row whose column `col` (0 = created_at, the partition column, 1 = seen_at, 2 = local_at, 3 = d) is
    /// `value`, the others valid.
    fn copy_one(route: Route, table: &str, value: &str, col: usize) -> (String, String) {
        let mut f = [
            "2026-09-05 10:00:00+00",
            "2026-09-05 10:00:00+00",
            "2026-09-05 10:00:00",
            "2026-09-05",
        ];
        f[col] = value;
        copy(route, table, &[row(1, f)])
    }

    const COLUMNS: [(usize, &str); 4] =
        [(0, "created_at"), (1, "seen_at"), (2, "local_at"), (3, "d")];

    /// The value of the report: `2026-13-45 99:99:99` in any timestamp or date column, the partition column
    /// included, through every route of the COPY, is refused as PostgreSQL refuses it, and nothing is written.
    /// Red before the fix: the COPY stored a timestamp in 2027 (a partition column: `does not fit any partition`).
    #[pg_test]
    fn an_impossible_timestamp_is_refused_by_every_route() {
        for (n, route) in ROUTES.into_iter().enumerate() {
            let table = format!("ts_imp_{n}");
            setup(&table);
            for (col, name) in COLUMNS {
                let bad = if col == 3 {
                    "2026-13-45"
                } else {
                    "2026-13-45 99:99:99"
                };
                let (result, rows) = copy_one(route, &table, bad, col);
                assert!(
                    result.contains(&format!("date/time field value out of range: \"{bad}\"")),
                    "{route:?} {name}: {result}"
                );
                assert_eq!(rows, "0", "{route:?} {name}: nothing is written");
            }
        }
    }

    /// Every field has its own range; none is let through, in any route and column.
    #[pg_test]
    fn each_field_out_of_range_is_refused_by_every_route() {
        for (n, route) in ROUTES.into_iter().enumerate() {
            let table = format!("ts_rng_{n}");
            setup(&table);
            for bad in [
                "2026-13-01 10:00:00+00",        // month
                "2026-00-10 10:00:00+00",        // month 0
                "2026-09-31 10:00:00+00",        // day past the month
                "2026-09-00 10:00:00+00",        // day 0
                "2025-02-29 10:00:00+00",        // not a leap year
                "2026-09-05 25:00:00+00",        // hour
                "2026-09-05 24:00:01+00",        // past 24:00:00
                "2026-09-05 24:00:00.999999+00", // past 24:00:00 by a fraction (PostgreSQL refuses it too)
                "2026-09-05 10:60:00+00",        // minute
                "2026-09-05 10:00:61+00",        // second
                "2026-09-05 13:00 PM",           // 12-hour clock
                "0000-09-05 10:00:00+00",        // year 0
            ] {
                for (col, name) in COLUMNS.into_iter().filter(|(c, _)| *c != 3) {
                    let (result, rows) = copy_one(route, &table, bad, col);
                    assert!(
                        result.contains(&format!("date/time field value out of range: \"{bad}\"")),
                        "{route:?} {name} {bad}: {result}"
                    );
                    assert_eq!(rows, "0", "{route:?} {name} {bad}");
                }
            }
            let (result, rows) = copy_one(route, &table, "2026-09-05 10:00:00+16", 1);
            assert!(
                result.contains("time zone displacement out of range: \"2026-09-05 10:00:00+16\""),
                "{route:?}: {result}"
            );
            assert_eq!(rows, "0");
        }
    }

    /// Text the parser does not read is a syntax error, with PostgreSQL's wording and a hint of what it reads
    /// (PostgreSQL accepts `infinity` and named zones, so the wording alone would read as if it refused them).
    #[pg_test]
    fn text_that_is_not_a_timestamp_is_a_syntax_error() {
        for (n, route) in ROUTES.into_iter().enumerate() {
            let table = format!("ts_syn_{n}");
            setup(&table);
            for bad in [
                "NOT-A-TIMESTAMP",
                "infinity",
                "2026-09-05 10:00:00 America/Sao_Paulo",
                "26-09-05 10:00:00",
                "2026-09-05 10:00:00 EST",
            ] {
                let (result, rows) = copy_one(route, &table, bad, 1);
                assert!(
                    result.contains(&format!("invalid input syntax for type timestamp with time zone: \"{bad}\" (deltax_compress_csv reads")),
                    "{route:?} {bad:?}: {result}"
                );
                assert_eq!(rows, "0", "{route:?} {bad:?}");
            }
            let (result, _) = copy_one(route, &table, "2026-09-05x", 2);
            assert!(
                result.contains("invalid input syntax for type timestamp: \"2026-09-05x\""),
                "{route:?}: {result}"
            );
            let (result, _) = copy_one(route, &table, "2026-09-05x", 3);
            assert!(
                result.contains("invalid input syntax for type date: \"2026-09-05x\""),
                "{route:?}: {result}"
            );
        }
    }

    /// The boundary is not tightened: what PostgreSQL accepts and the parser reads is stored with the right instant,
    /// in every route, and each column type reads the zone as PostgreSQL does: `timestamptz` applies it,
    /// `timestamp` drops it, `date` drops the time and the zone (review of #18: the first version applied the zone
    /// to all three). The expected values were checked against PostgreSQL's own COPY.
    #[pg_test]
    fn valid_timestamps_are_stored_as_postgres_does_by_every_route() {
        for (n, route) in ROUTES.into_iter().enumerate() {
            let table = format!("ts_ok_{n}");
            setup(&table);
            let rows = vec![
                row(
                    1,
                    [
                        "2026-09-05 10:00:00+00",
                        "2026-09-05 10:00:00.123456+00",
                        "2026-09-05 10:00:00",
                        "2026-09-05",
                    ],
                ),
                row(
                    2,
                    [
                        "2026-09-05 24:00:00+00",
                        "2026-09-05T10:00:00Z",
                        "2026-09-05 23:59:60",
                        "2026-09-06",
                    ],
                ),
                row(
                    3,
                    [
                        "2026-09-05 10:00:00+00",
                        "2026-09-05 10:00:00-03:30",
                        "2026-09-05 10:00:00.5+03",
                        "2026-09-05 23:30:00-05",
                    ],
                ),
                row(
                    4,
                    [
                        "2026-09-05 10:00:00+00",
                        "2026-09-05 10:00:00+0530",
                        "2026-09-05 00:00:00 +03",
                        "2026-09-05 00:30:00+05",
                    ],
                ),
                row(
                    5,
                    [
                        "2026-09-05 10:00:00+00",
                        "2026-09-05 10:00:00+03",
                        "2026-09-05 12:34:56 -03:30",
                        "2026-09-05 10:00:00 UTC",
                    ],
                ),
                row(
                    6,
                    [
                        "2026-09-05 10:00:00+00",
                        "2026-09-05 10:00:00 UTC",
                        "2026-09-05 12:34:56 utc",
                        "2026-09-05 10:00:00 +03",
                    ],
                ),
                // the forms the base parser read and PostgreSQL accepts (review of #18)
                row(
                    7,
                    [
                        "2026-09-05 10:00 +00",
                        "2026-09-05 10:00:00 utc",
                        "2026-09-05 10:00:00 Zulu",
                        "2026/09/05",
                    ],
                ),
                row(
                    8,
                    [
                        "2026-09-05 10:00 +00",
                        "2026-09-05 10:00:00 ZULU",
                        "2026-09-05 10:00:00 zulu",
                        "2026-9-5",
                    ],
                ),
                row(
                    9,
                    [
                        "2026-09-05 10:00 +00",
                        "2026/09/05 10:00:00",
                        "2026-9-5 10:00",
                        "2026-09-05 10:00",
                    ],
                ),
                row(
                    10,
                    [
                        "2026-09-05 10:00 +00",
                        "2026-09-05 10:00:00.1234567+00",
                        "2026-09-05 10:00:00.9999995",
                        "2026-09-05 12:00 AM",
                    ],
                ),
            ];
            let (result, count) = copy(route, &table, &rows);
            assert_eq!(result, "ok", "{route:?}");
            assert_eq!(count, "10", "{route:?}");
            run("SET LOCAL TIME ZONE 'UTC'");
            let got = one_text(&format!(
                "SELECT string_agg(created_at::text || '|' || seen_at::text || '|' || local_at::text || '|' || d::text, E'\\n' ORDER BY id)
                   FROM {table}"
            ));
            assert_eq!(
                got,
                "2026-09-05 10:00:00+00|2026-09-05 10:00:00.123456+00|2026-09-05 10:00:00|2026-09-05\n\
                 2026-09-06 00:00:00+00|2026-09-05 10:00:00+00|2026-09-06 00:00:00|2026-09-06\n\
                 2026-09-05 10:00:00+00|2026-09-05 13:30:00+00|2026-09-05 10:00:00.5|2026-09-05\n\
                 2026-09-05 10:00:00+00|2026-09-05 04:30:00+00|2026-09-05 00:00:00|2026-09-05\n\
                 2026-09-05 10:00:00+00|2026-09-05 07:00:00+00|2026-09-05 12:34:56|2026-09-05\n\
                 2026-09-05 10:00:00+00|2026-09-05 10:00:00+00|2026-09-05 12:34:56|2026-09-05\n\
                 2026-09-05 10:00:00+00|2026-09-05 10:00:00+00|2026-09-05 10:00:00|2026-09-05\n\
                 2026-09-05 10:00:00+00|2026-09-05 10:00:00+00|2026-09-05 10:00:00|2026-09-05\n\
                 2026-09-05 10:00:00+00|2026-09-05 10:00:00+00|2026-09-05 10:00:00|2026-09-05\n\
                 2026-09-05 10:00:00+00|2026-09-05 10:00:00.123457+00|2026-09-05 10:00:01|2026-09-05",
                "{route:?}"
            );
        }
    }

    /// A bad row among good ones fails the whole COPY, and nothing of it is written.
    #[pg_test]
    fn one_bad_row_among_good_ones_writes_nothing() {
        for (n, route) in ROUTES.into_iter().enumerate() {
            let table = format!("ts_mix_{n}");
            setup(&table);
            let rows = vec![
                row(
                    1,
                    [
                        "2026-09-05 10:00:00+00",
                        "2026-09-05 10:00:00+00",
                        "2026-09-05 10:00:00",
                        "2026-09-05",
                    ],
                ),
                row(
                    2,
                    [
                        "2026-09-05 11:00:00+00",
                        "2026-13-45 99:99:99",
                        "2026-09-05 10:00:00",
                        "2026-09-05",
                    ],
                ),
                row(
                    3,
                    [
                        "2026-09-05 12:00:00+00",
                        "2026-09-05 10:00:00+00",
                        "2026-09-05 10:00:00",
                        "2026-09-05",
                    ],
                ),
            ];
            let (result, count) = copy(route, &table, &rows);
            assert!(
                result.contains("date/time field value out of range: \"2026-13-45 99:99:99\""),
                "{route:?}: {result}"
            );
            assert_eq!(count, "0", "{route:?}");
        }
    }

    /// The partition column is read as its type is, and the row goes to the partition PostgreSQL would put it in: a
    /// `timestamp` partition column drops the zone (the first version applied the zone to the partition column of
    /// every type and routed the row by an instant PostgreSQL does not compute), a `timestamptz` one applies it. The
    /// value sits near the boundary of the partitions ([2026-08-05, 2026-09-04) and [2026-09-04, 2026-10-04)) so
    /// that the zone moves it across: the partition that receives the COPY is the one compressed. A deltax
    /// partition column is a timestamp or a timestamptz.
    #[pg_test]
    fn the_partition_column_is_read_by_its_type() {
        for (n, route) in ROUTES.into_iter().enumerate() {
            for (kind, column, value, want, partition) in [
                (
                    "timestamp",
                    "ts",
                    "2026-09-03 23:30:00-05",
                    "2026-09-03 23:30:00",
                    "p20260805",
                ),
                (
                    "timestamptz",
                    "tz",
                    "2026-09-03 23:30:00-05",
                    "2026-09-04 04:30:00+00",
                    "p20260904",
                ),
            ] {
                let table = format!("pk_{column}_{n}");
                run("SET LOCAL pg_deltax.mock_now = '2026-09-10'");
                run(&format!(
                    "CREATE TABLE {table} (id bigint NOT NULL, {column} {kind} NOT NULL, note text, PRIMARY KEY (id, {column}))"
                ));
                run(&format!(
                    "SELECT deltax.deltax_create_table('{table}', '{column}', '30 days'::interval, 0)"
                ));
                run(&format!(
                    "SELECT deltax.deltax_enable_compression('{table}', order_by => ARRAY['{column}'])"
                ));
                run("SET LOCAL pg_deltax.mock_now = '2026-10-17'");
                run(&format!(
                    "SET LOCAL pg_deltax.parallel_workers = {}",
                    route.workers()
                ));
                let sep = if matches!(route, Route::Csv) {
                    ","
                } else {
                    "\t"
                };
                let mut text = format!("1{sep}{value}{sep}a");
                if !matches!(route, Route::TextParallelNoEol) {
                    text.push('\n');
                }
                let path = file_with(&table, &text);
                let result = outcome(&format!(
                    "COPY {table} (id, {column}, note) FROM '{path}' WITH (FORMAT {})",
                    route.format()
                ));
                let _ = std::fs::remove_file(&path);
                assert_eq!(result, "ok", "{route:?} {kind}");
                assert_eq!(
                    one_text(&format!("SELECT {column}::text FROM {table}")),
                    want,
                    "{route:?} {kind}"
                );
                assert_eq!(
                    one_text(&format!(
                        "SELECT string_agg(table_name, ',') FROM deltax.deltax_partition WHERE table_name LIKE '{table}\\_p%' AND is_compressed"
                    )),
                    format!("{table}_{partition}"),
                    "{route:?} {kind}: the partition that took the row"
                );
                // and an impossible value in it is refused as in the other columns
                let bad = if kind == "date" {
                    "2026-13-45"
                } else {
                    "2026-13-45 99:99:99"
                };
                let table2 = format!("pk_bad_{column}_{n}");
                run("SET LOCAL pg_deltax.mock_now = '2026-09-10'");
                run(&format!(
                    "CREATE TABLE {table2} (id bigint NOT NULL, {column} {kind} NOT NULL, note text, PRIMARY KEY (id, {column}))"
                ));
                run(&format!(
                    "SELECT deltax.deltax_create_table('{table2}', '{column}', '30 days'::interval, 0)"
                ));
                run(&format!(
                    "SELECT deltax.deltax_enable_compression('{table2}', order_by => ARRAY['{column}'])"
                ));
                run("SET LOCAL pg_deltax.mock_now = '2026-10-17'");
                let mut text = format!("1{sep}{bad}{sep}a");
                if !matches!(route, Route::TextParallelNoEol) {
                    text.push('\n');
                }
                let path = file_with(&table2, &text);
                let result = outcome(&format!(
                    "COPY {table2} (id, {column}, note) FROM '{path}' WITH (FORMAT {})",
                    route.format()
                ));
                let _ = std::fs::remove_file(&path);
                assert!(
                    result.contains(&format!("date/time field value out of range: \"{bad}\"")),
                    "{route:?} {kind}: {result}"
                );
            }
        }
    }
}
