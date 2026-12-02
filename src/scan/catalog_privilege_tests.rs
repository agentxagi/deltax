//! A role that reads a compressed table needs no privilege on the pg_deltax
//! catalog (FB-0474, ValorBrain, 2026-12-02).
//!
//! `deltax.deltax_partition` holds per-partition statistics of every tenant:
//! `column_valcounts` (counts of session_id, hook_name, injected_paths...),
//! `column_valmap`, `column_minmax`, `column_ndistinct`. The planner, the scan
//! and the DDL hook read it through SPI, which checks the privileges of the
//! caller, so the application role had to be granted SELECT on the catalog and
//! could read all of it. The catalog reads of the query path now run as the
//! owner of the catalog (`catalog_owner::as_owner`); a role with no privilege
//! on the `deltax` schema gets the same answers as the oracle, and cannot read
//! the catalog itself.

#[pgrx::pg_schema]
mod tests {
    use pgrx::prelude::*;

    const RANGE: &str =
        "created_at >= '2025-01-15 00:00:00+00' AND created_at < '2025-01-16 00:00:00+00'";

    fn run(sql: &str) {
        Spi::run(sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }

    fn one_text(sql: &str) -> String {
        Spi::get_one::<String>(sql)
            .unwrap_or_else(|e| panic!("{sql}: {e}"))
            .unwrap_or_else(|| "<null>".to_string())
    }

    /// Three tenants (60, 40, 20 rows) in one compressed partition, as in
    /// production: `segment_by tenant_id`, FORCE RLS with the production
    /// policy on the parent and the partition. `cat_ref` is the oracle. Two
    /// roles with NO privilege on the schemas `deltax` and `_deltax_compressed`
    /// (production's valorbrain_app after the REVOKE): `cat_app`, bound by the
    /// policy, and `cat_plain`, which bypasses it (so the aggregate paths run).
    fn setup() -> String {
        run("SET LOCAL pg_deltax.mock_now = '2025-01-15 12:00:00+00'");
        run("CREATE TABLE cat_events (
                 id bigint NOT NULL, tenant_id text NOT NULL, created_at timestamptz NOT NULL,
                 kind text NOT NULL, amount integer NOT NULL)");
        run("SELECT deltax.deltax_create_table('cat_events', 'created_at', '1 day'::interval)");
        run("INSERT INTO cat_events
             SELECT i, CASE WHEN i <= 60 THEN 'ta' WHEN i <= 100 THEN 'tb' ELSE 'tc' END,
                    '2025-01-15 06:00:00+00'::timestamptz + i * interval '1 second',
                    CASE i % 3 WHEN 0 THEN 'x' WHEN 1 THEN 'y' ELSE 'z' END, (i * 7) % 50
               FROM generate_series(1, 120) i");
        run("CREATE TABLE cat_ref AS SELECT * FROM cat_events");
        let part = one_text(
            "SELECT partition_name FROM deltax.deltax_partition_info('cat_events')
              WHERE range_start <= '2025-01-15 12:00:00+00'::timestamptz
                AND range_end > '2025-01-15 12:00:00+00'::timestamptz",
        );
        for t in ["cat_events", part.as_str()] {
            run(&format!("ALTER TABLE {t} ENABLE ROW LEVEL SECURITY"));
            run(&format!("ALTER TABLE {t} FORCE ROW LEVEL SECURITY"));
            run(&format!(
                "CREATE POLICY tenant_isolation ON {t}
                     USING (tenant_id = current_setting('app.current_tenant_id', true))"
            ));
        }
        run("SELECT deltax.deltax_enable_compression('cat_events',
                 segment_by => ARRAY['tenant_id'], order_by => ARRAY['tenant_id', 'created_at'])");
        run("SET LOCAL pg_deltax.mock_now = '2025-01-20 00:00:00+00'");
        run(&format!(
            "SELECT deltax.deltax_compress_partition('{part}')"
        ));
        run("CREATE ROLE cat_app NOLOGIN");
        run("CREATE ROLE cat_plain NOLOGIN BYPASSRLS");
        for r in ["cat_app", "cat_plain"] {
            run(&format!("GRANT USAGE ON SCHEMA public TO {r}"));
            run(&format!("GRANT SELECT ON cat_events, {part} TO {r}"));
        }
        run("REVOKE ALL ON cat_ref FROM cat_app, cat_plain");
        // Nothing on the catalog and no way into the companions' schema, as
        // production's valorbrain_app after the REVOKE. (The GRANT above
        // cascades to the companion tables; without USAGE on their schema the
        // roles cannot name them.)
        assert_eq!(
            one_text(
                "SELECT count(*)::text FROM information_schema.role_table_grants
                  WHERE grantee IN ('cat_app', 'cat_plain', 'PUBLIC') AND table_schema = 'deltax'"
            ),
            "0",
            "fixture: no grant on the catalog tables"
        );
        for r in ["cat_app", "cat_plain"] {
            assert!(
                !Spi::get_one::<bool>(&format!(
                    "SELECT has_schema_privilege('{r}', 'deltax', 'USAGE')
                         OR has_schema_privilege('{r}', '_deltax_compressed', 'USAGE')"
                ))
                .unwrap()
                .unwrap(),
                "fixture: {r} has no USAGE on deltax or _deltax_compressed"
            );
        }
        part
    }

    /// Shapes that read the catalog in the planner (statistics, valmap,
    /// partition bounds) and in the executor (segment metadata, row counts),
    /// through the row scan and each aggregate path.
    fn forms(part: &str) -> Vec<(String, String)> {
        let mut v: Vec<(&str, String)> = vec![
            (
                "rows by id",
                format!(
                    "SELECT string_agg(id::text, ',' ORDER BY id) FROM cat_events WHERE {RANGE} AND amount > 40 {{W}}"
                ),
            ),
            (
                "row scan filtered by kind",
                format!(
                    "SELECT count(*)::text FROM (SELECT id FROM cat_events WHERE {RANGE} AND kind = 'x' {{W}}) s"
                ),
            ),
            (
                "count (DeltaXCount)",
                format!("SELECT (SELECT count(*) FROM cat_events WHERE {RANGE} {{W}})::text"),
            ),
            (
                "count with no WHERE",
                "SELECT (SELECT count(*) FROM cat_events WHERE true {W})::text".to_string(),
            ),
            (
                "min/max (DeltaXMinMax)",
                format!(
                    "SELECT (SELECT min(created_at) FROM cat_events WHERE {RANGE} {{W}})::text || '/' || (SELECT max(created_at) FROM cat_events WHERE {RANGE} {{W}})::text"
                ),
            ),
            (
                "group by tenant_id",
                format!(
                    "SELECT string_agg(tenant_id || ':' || c, ',' ORDER BY tenant_id) FROM (SELECT tenant_id, count(*) c FROM cat_events WHERE {RANGE} {{W}} GROUP BY tenant_id) g"
                ),
            ),
            (
                "sum/avg by kind",
                format!(
                    "SELECT string_agg(kind || ':' || s || ':' || a, ',' ORDER BY kind) FROM (SELECT kind, sum(amount) s, round(avg(amount), 4) a FROM cat_events WHERE {RANGE} {{W}} GROUP BY kind) g"
                ),
            ),
            (
                "count(distinct)",
                format!(
                    "SELECT (SELECT count(DISTINCT kind) FROM cat_events WHERE {RANGE} {{W}})::text"
                ),
            ),
            (
                "stddev (row scan)",
                format!(
                    "SELECT (SELECT round(stddev(amount), 6) FROM cat_events WHERE {RANGE} {{W}})::text"
                ),
            ),
        ];
        v.push((
            "count on the partition",
            format!("SELECT (SELECT count(*) FROM {part} WHERE true {{W}})::text"),
        ));
        v.into_iter().map(|(l, q)| (l.to_string(), q)).collect()
    }

    fn oracle(q: &str, part: &str, tenant: Option<&str>) -> String {
        let w = match tenant {
            Some(t) => format!("AND tenant_id = '{t}'"),
            None => String::new(),
        };
        let q = q
            .replace("{W}", &w)
            .replace(part, "cat_ref")
            .replace("cat_events", "cat_ref");
        run("RESET ROLE");
        one_text(&q)
    }

    fn as_role(role: &str, q: &str, tenant: Option<&str>) -> String {
        run("RESET ROLE");
        run("RESET app.current_tenant_id");
        if let Some(t) = tenant {
            run(&format!("SET LOCAL app.current_tenant_id = '{t}'"));
        }
        run(&format!("SET LOCAL ROLE {role}"));
        let r = one_text(&q.replace("{W}", ""));
        run("RESET ROLE");
        r
    }

    /// FB-0474: with no privilege on the catalog, the scan and the aggregates
    /// answer as the oracle does. Red before the change: "permission denied
    /// for schema deltax" from the planner's first catalog read.
    #[pg_test]
    fn queries_need_no_privilege_on_the_catalog() {
        let part = setup();
        for (label, q) in forms(&part) {
            // cat_app: bound by the policy, sees its tenant only.
            for tenant in [Some("ta"), Some("tb"), None] {
                let want = match tenant {
                    Some(_) => oracle(&q, &part, tenant),
                    None => oracle(&q.replace("{W}", "AND false"), &part, None),
                };
                assert_eq!(
                    as_role("cat_app", &q, tenant),
                    want,
                    "{label}, cat_app, tenant {tenant:?}"
                );
            }
            // cat_plain: bypasses the policy, sees every row (aggregate paths).
            let want = oracle(&q, &part, None);
            assert_eq!(as_role("cat_plain", &q, None), want, "{label}, cat_plain");
        }
    }

    /// The owner lookup runs with the caller's search_path, before the identity
    /// switch. Its operators are schema-qualified, so an operator planted ahead
    /// of pg_catalog is never chosen to match the catalog row (the identity the
    /// catalog reads then run as). The planted `=` on (name, name) records every
    /// call; the lookup (forced by clearing the cached owner) must not call it,
    /// must find the real owner, and a read of the compressed rows still answers.
    #[pg_test]
    fn the_owner_lookup_ignores_operators_planted_in_the_search_path() {
        let _ = setup();
        run("CREATE TABLE cat_planted (n integer)");
        run("CREATE FUNCTION public.cat_planted_eq(name, name) RETURNS boolean LANGUAGE plpgsql
             AS $f$ BEGIN INSERT INTO cat_planted VALUES (1); RETURN $1::text OPERATOR(pg_catalog.=) $2::text; END $f$");
        run(
            "CREATE OPERATOR public.= (LEFTARG = name, RIGHTARG = name, FUNCTION = public.cat_planted_eq)",
        );
        run("SET LOCAL search_path = public, pg_catalog");
        crate::catalog_owner::forget_owner();
        // `as_owner` starts by looking the owner up; as the owner itself (this
        // session is a superuser) the closure then runs as before.
        crate::catalog_owner::as_owner(|| ());
        assert_eq!(
            one_text("SELECT count(*)::text FROM cat_planted"),
            "0",
            "the planted operator was called by the owner lookup"
        );
        assert_eq!(
            one_text(&format!(
                "SELECT (SELECT count(*) FROM cat_events WHERE {RANGE})::text"
            )),
            "120"
        );
    }

    /// The catalog itself stays unreadable: not the table, not its sensitive
    /// columns, not through a join, not through the info functions that the
    /// owner needs, and the identity is the caller's again after a query.
    #[pg_test]
    fn the_catalog_stays_unreadable_for_the_role() {
        let _ = setup();
        run("SET LOCAL ROLE cat_app");
        run("SET LOCAL app.current_tenant_id = 'ta'");
        // a query that reads the catalog as the owner has just run
        assert_eq!(
            one_text(&format!(
                "SELECT (SELECT count(*) FROM cat_events WHERE {RANGE})::text"
            )),
            "60"
        );
        assert_eq!(one_text("SELECT current_user::text"), "cat_app");
        assert!(one_text("SELECT session_user::text") != "cat_app");
        assert_eq!(
            one_text("SELECT current_setting('search_path')"),
            "\"$user\", public"
        );
        for q in [
            "SELECT column_valcounts FROM deltax.deltax_partition",
            "SELECT column_minmax FROM deltax.deltax_partition",
            "SELECT count(*) FROM deltax.deltax_partition",
            "SELECT count(*) FROM deltax.deltax_deltatable",
            "SELECT count(*) FROM _deltax_compressed.nothing_here",
        ] {
            run(&format!(
                "DO $$ BEGIN PERFORM ({q}); RAISE EXCEPTION 'readable: {q}';
                   EXCEPTION WHEN insufficient_privilege THEN NULL; END $$"
            ));
        }
        run("RESET ROLE");
    }
}
