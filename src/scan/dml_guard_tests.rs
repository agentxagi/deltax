//! DML on a compressed partition is refused whatever shape it takes (FB-0476,
//! independent review of FB-0474, 2026-12-02).
//!
//! The ExecutorStart guard looked at the top-level command only: INSERT,
//! UPDATE and DELETE. A MERGE (its own command type) and a data-modifying CTE
//! (`WITH d AS (DELETE ... RETURNING ...) SELECT ...`, a SELECT at the top)
//! slipped through to the executor, which failed on the missing ctid of the
//! DeltaX scan: "attribute 1 of type ... has wrong type, Table has type
//! bigint, but query expects oid", even for a superuser. The guard now reads
//! the statement's result relations, the target of every ModifyTable node.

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

    /// Two daily partitions: ids 1..60 on 2025-01-15 (compressed) and ids
    /// 101..140 on 2025-01-16 (open). `dml_ref_*` hold the compressed rows'
    /// count and sum to prove that nothing changed.
    fn setup() -> (String, String) {
        run("SET LOCAL pg_deltax.mock_now = '2025-01-16 12:00:00+00'");
        run("CREATE TABLE dml_events (
                 id bigint NOT NULL, tenant_id text NOT NULL, created_at timestamptz NOT NULL,
                 amount integer NOT NULL, PRIMARY KEY (id, created_at))");
        run("SELECT deltax.deltax_create_table('dml_events', 'created_at', '1 day'::interval)");
        run("INSERT INTO dml_events
             SELECT i, CASE WHEN i <= 30 THEN 'ta' ELSE 'tb' END,
                    '2025-01-15 06:00:00+00'::timestamptz + i * interval '1 second', i
               FROM generate_series(1, 60) i");
        run("INSERT INTO dml_events
             SELECT i, 'tb', '2025-01-16 06:00:00+00'::timestamptz + (i - 100) * interval '1 second', i
               FROM generate_series(101, 140) i");
        run("SELECT deltax.deltax_enable_compression('dml_events',
                 segment_by => ARRAY['tenant_id'], order_by => ARRAY['tenant_id', 'created_at'])");
        let part_of = |day: &str| {
            one_text(&format!(
                "SELECT partition_name FROM deltax.deltax_partition_info('dml_events')
                  WHERE range_start <= '{day} 12:00:00+00'::timestamptz
                    AND range_end > '{day} 12:00:00+00'::timestamptz"
            ))
        };
        let compressed = part_of("2025-01-15");
        let open = part_of("2025-01-16");
        run("SET LOCAL pg_deltax.mock_now = '2025-01-16 00:00:00+00'");
        run(&format!(
            "SELECT deltax.deltax_compress_partition('{compressed}')"
        ));
        run("SET LOCAL pg_deltax.mock_now = '2025-01-16 12:00:00+00'");
        (compressed, open)
    }

    fn fingerprint() -> String {
        one_text(
            "SELECT count(*) || '/' || sum(amount) || '/' || md5(string_agg(id::text, ',' ORDER BY id))
               FROM dml_events",
        )
    }

    /// A MERGE or a data-modifying CTE that reaches a compressed partition
    /// gets the same refusal as a plain UPDATE or DELETE, and changes nothing.
    /// Red before the fix: MERGE and the CTEs ended in "attribute 1 of type
    /// dml_events has wrong type".
    #[pg_test]
    fn merge_and_modifying_ctes_on_a_compressed_partition_are_refused() {
        let (compressed, _open) = setup();
        let before = fingerprint();
        let t = "'2025-01-15 06:00:05+00'";
        let cases: Vec<(&str, String, &str)> = vec![
            ("plain UPDATE", "UPDATE dml_events SET amount = 0 WHERE id = 5".into(), "cannot UPDATE compressed partition"),
            ("plain DELETE", "DELETE FROM dml_events WHERE id = 5".into(), "cannot DELETE from compressed partition"),
            ("MERGE ... UPDATE", format!("MERGE INTO dml_events t USING (SELECT 5::bigint AS i) s ON t.id = s.i AND t.created_at = {t} WHEN MATCHED THEN UPDATE SET amount = 0"), "cannot MERGE into compressed partition"),
            ("MERGE ... DELETE", format!("MERGE INTO dml_events t USING (SELECT 5::bigint AS i) s ON t.id = s.i AND t.created_at = {t} WHEN MATCHED THEN DELETE"), "cannot MERGE into compressed partition"),
            ("MERGE that matches nothing", "MERGE INTO dml_events t USING (SELECT 9999::bigint AS i) s ON t.id = s.i WHEN MATCHED THEN UPDATE SET amount = 0".into(), "cannot MERGE into compressed partition"),
            ("CTE DELETE ... RETURNING", "WITH d AS (DELETE FROM dml_events WHERE id = 5 RETURNING id) SELECT count(*) FROM d".into(), "cannot modify compressed partition"),
            ("CTE UPDATE ... RETURNING", "WITH u AS (UPDATE dml_events SET amount = 0 WHERE id = 5 RETURNING id) SELECT count(*) FROM u".into(), "cannot modify compressed partition"),
            // Deliberate: the plan of a MERGE has the compressed partition among its result
            // relations unless the ON clause excludes it by time, even when the only
            // action is INSERT (which used to be let through). Give such a MERGE a time
            // predicate in ON that leaves the compressed range out.
            ("INSERT-only MERGE without a time predicate in ON", "MERGE INTO dml_events t USING (SELECT 9001::bigint AS i) s ON t.id = s.i WHEN NOT MATCHED THEN INSERT VALUES (9001, 'tb', '2025-01-16 07:00:00+00', 5)".into(), "cannot MERGE into compressed partition"),
            ("INSERT fed by a CTE DELETE", "WITH d AS (DELETE FROM dml_events WHERE id = 5 RETURNING id, tenant_id, created_at, amount) INSERT INTO dml_events SELECT id + 1000, tenant_id, created_at + interval '1 day', amount FROM d".into(), "cannot modify compressed partition"),
        ];
        for (label, sql, want) in cases {
            let got = outcome(&sql);
            assert!(
                got.starts_with(want)
                    && got.contains(&compressed)
                    && got.ends_with("decompress it first"),
                "{label}: wanted '{want} \"{compressed}\", decompress it first', got: {got}"
            );
        }
        assert_eq!(
            fingerprint(),
            before,
            "the refused statements changed nothing"
        );
    }

    /// The shapes that have to be refused on the compressed partition.
    fn assert_guard_is_on(when: &str) {
        let cases: Vec<(&str, &str, &str)> = vec![
            (
                "UPDATE",
                "UPDATE dml_events SET amount = 0 WHERE id = 5",
                "cannot UPDATE compressed partition",
            ),
            (
                "DELETE",
                "DELETE FROM dml_events WHERE id = 5",
                "cannot DELETE from compressed partition",
            ),
            (
                "MERGE",
                "MERGE INTO dml_events t USING (SELECT 5::bigint AS i) s ON t.id = s.i WHEN MATCHED THEN UPDATE SET amount = 0",
                "cannot MERGE into compressed partition",
            ),
            (
                "CTE DELETE",
                "WITH d AS (DELETE FROM dml_events WHERE id = 5 RETURNING id) SELECT count(*) FROM d",
                "cannot modify compressed partition",
            ),
        ];
        for (label, sql, want) in cases {
            let got = outcome(sql);
            assert!(
                got.starts_with(want),
                "{label} {when}: wanted '{want} ...', got: {got}"
            );
        }
    }

    /// The guard is only switched off while pg_deltax writes on its own behalf.
    /// A decompress that fails halfway must put it back: with it left off, the
    /// next UPDATE on the compressed partition goes past the guard onto the
    /// truncated heap and reports `UPDATE 0` instead of an error. Red before the
    /// fix: the statements below answer "ok".
    #[pg_test]
    fn a_failed_decompress_does_not_leave_the_guard_off() {
        let (compressed, _open) = setup();
        let before = fingerprint();
        // The compressed rows violate this CHECK, so the INSERT of the decompress fails.
        run(&format!(
            "ALTER TABLE {compressed} ADD CONSTRAINT dml_bad CHECK (amount < 0) NOT VALID"
        ));
        let failed = outcome(&format!(
            "SELECT deltax.deltax_decompress_partition('{compressed}')"
        ));
        assert!(
            failed.contains("check constraint"),
            "the decompress was meant to fail on the CHECK, got: {failed}"
        );
        assert_guard_is_on("after a failed decompress");
        assert_eq!(fingerprint(), before, "nothing changed");
    }

    /// Same for the COPY ... FORMAT deltax_compress handler, which also switches
    /// the guard off while it writes: a COPY that fails inside it (here, a target
    /// that is not a deltax table) must leave the guard on.
    #[pg_test]
    fn a_failed_copy_does_not_leave_the_guard_off() {
        let (_compressed, _open) = setup();
        let before = fingerprint();
        run("CREATE TABLE dml_plain (id bigint)");
        let failed = outcome("COPY dml_plain FROM '/dev/null' WITH (FORMAT deltax_compress)");
        assert!(
            failed.contains("is not a deltax table"),
            "the COPY was meant to fail inside the handler, got: {failed}"
        );
        assert_guard_is_on("after a failed COPY");
        assert_eq!(fingerprint(), before, "nothing changed");
    }

    /// EXPLAIN without ANALYZE runs nothing, so it is not refused (it was not
    /// for a MERGE before the guard looked at result relations); EXPLAIN ANALYZE
    /// runs the statement and is.
    #[pg_test]
    fn explain_without_analyze_is_not_refused() {
        let (_compressed, _open) = setup();
        let before = fingerprint();
        let shapes = [
            "UPDATE dml_events SET amount = 0 WHERE id = 5",
            "DELETE FROM dml_events WHERE id = 5",
            "MERGE INTO dml_events t USING (SELECT 5::bigint AS i) s ON t.id = s.i WHEN MATCHED THEN UPDATE SET amount = 0",
            "WITH d AS (DELETE FROM dml_events WHERE id = 5 RETURNING id) SELECT count(*) FROM d",
        ];
        for sql in shapes {
            assert_eq!(
                outcome(&format!("EXPLAIN (COSTS OFF) {sql}")),
                "ok",
                "EXPLAIN {sql}"
            );
            let analyzed = outcome(&format!("EXPLAIN (ANALYZE, COSTS OFF) {sql}"));
            assert!(
                analyzed.contains("compressed partition")
                    && analyzed.ends_with("decompress it first"),
                "EXPLAIN ANALYZE {sql}: got {analyzed}"
            );
        }
        assert_eq!(fingerprint(), before, "nothing changed");
    }

    /// What was allowed stays allowed: the same shapes on a partition that is
    /// not compressed, a MERGE that only inserts into the open range, and the
    /// reads.
    #[pg_test]
    fn the_same_statements_still_work_on_an_open_partition() {
        let (_compressed, open) = setup();
        assert_eq!(
            outcome(
                "MERGE INTO dml_events t USING (SELECT 105::bigint AS i) s ON t.id = s.i AND t.created_at = '2025-01-16 06:00:05+00' WHEN MATCHED THEN UPDATE SET amount = -1"
            ),
            "ok"
        );
        assert_eq!(
            one_text("SELECT amount::text FROM dml_events WHERE id = 105"),
            "-1"
        );
        assert_eq!(
            outcome(
                "WITH d AS (DELETE FROM dml_events WHERE id = 106 AND created_at = '2025-01-16 06:00:06+00' RETURNING id) SELECT count(*) FROM d"
            ),
            "ok"
        );
        assert_eq!(
            one_text("SELECT count(*)::text FROM dml_events WHERE id = 106"),
            "0"
        );
        assert_eq!(
            outcome(
                "UPDATE dml_events SET amount = -2 WHERE id = 107 AND created_at = '2025-01-16 06:00:07+00'"
            ),
            "ok"
        );
        // INSERT-only MERGE into the open range of a table that has a compressed partition.
        let inserted = outcome(
            "MERGE INTO dml_events t USING (SELECT 500::bigint AS i) s ON t.id = s.i AND t.created_at = '2025-01-16 07:00:00+00' WHEN NOT MATCHED THEN INSERT VALUES (500, 'tb', '2025-01-16 07:00:00+00', 5)",
        );
        assert_eq!(
            inserted, "ok",
            "INSERT-only MERGE into the open partition {open}"
        );
        assert_eq!(
            one_text("SELECT count(*)::text FROM dml_events WHERE id = 500"),
            "1"
        );
        // A compressed table that is only READ by the statement keeps its scan:
        // UPDATE ... FROM and MERGE ... USING over the compressed rows.
        run("CREATE TABLE dml_other (id bigint PRIMARY KEY, v integer NOT NULL)");
        run("INSERT INTO dml_other SELECT i, 0 FROM generate_series(1, 5) i");
        assert_eq!(
            outcome(
                "UPDATE dml_other o SET v = c.amount FROM dml_events c WHERE c.id = o.id AND c.created_at < '2025-01-16'"
            ),
            "ok"
        );
        assert_eq!(
            one_text("SELECT string_agg(v::text, ',' ORDER BY id) FROM dml_other"),
            "1,2,3,4,5"
        );
        assert_eq!(
            outcome(
                "MERGE INTO dml_other o USING (SELECT id, amount FROM dml_events WHERE created_at < '2025-01-16' AND id <= 5) c ON o.id = c.id WHEN MATCHED THEN UPDATE SET v = c.amount * 10"
            ),
            "ok"
        );
        assert_eq!(
            one_text("SELECT string_agg(v::text, ',' ORDER BY id) FROM dml_other"),
            "10,20,30,40,50"
        );
        // Reads of the compressed rows are untouched.
        assert_eq!(
            one_text("SELECT count(*)::text FROM dml_events WHERE created_at < '2025-01-16'"),
            "60"
        );
    }
}
