//! Row-level security over compressed partitions (FB-0470, ValorBrain,
//! 2026-12-01).
//!
//! The aggregate paths (`DeltaXCount`, `DeltaXMinMax`, `DeltaXAgg`) read their
//! WHERE clause from `parse->jointree->quals`, which holds the user's
//! predicate only. The policy of a table with row-level security sits in
//! `rte->securityQuals`; PostgreSQL turns it into restriction clauses of the
//! relation, and the scan paths apply those. The aggregate paths never saw
//! them: with a WHERE clause on the query, `count(*)` over the range counted
//! every tenant's rows, and `GROUP BY tenant_id` listed the other tenants. A
//! role bound by the policy must get exactly what the oracle (a plain heap
//! copy filtered by the same tenant) gives, and a role the policy does not
//! bind (superuser, BYPASSRLS) must keep the fast paths.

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

    fn explain(sql: &str) -> String {
        let query = format!("EXPLAIN (COSTS OFF) {sql}");
        Spi::connect(|client| {
            let rows = client
                .select(&query, None, &[])
                .unwrap_or_else(|e| panic!("{query}: {e}"));
            let mut lines = Vec::new();
            for row in rows {
                lines.push(row.get::<String>(1).unwrap().unwrap_or_default());
            }
            lines.join("\n")
        })
    }

    /// Three tenants (60, 40 and 20 rows) in one compressed partition, with
    /// `segment_by tenant_id` as in `context_usage`. The policy is the one of
    /// production: `tenant_id = current_setting('app.current_tenant_id', true)`,
    /// forced, on the parent and on the partition (RLS has to be on before the
    /// partition is compressed). `rls_ref` is the oracle, a heap copy that
    /// nobody but the test owner may read. Returns the partition's name.
    fn setup() -> String {
        run("SET LOCAL pg_deltax.mock_now = '2025-01-15 12:00:00+00'");
        run("CREATE TABLE rls_events (
                 id         bigint      NOT NULL,
                 tenant_id  text        NOT NULL,
                 created_at timestamptz NOT NULL,
                 kind       text        NOT NULL,
                 amount     integer     NOT NULL
             )");
        run("SELECT deltax.deltax_create_table('rls_events', 'created_at', '1 day'::interval)");
        run("INSERT INTO rls_events
             SELECT i, CASE WHEN i <= 60 THEN 'ta' WHEN i <= 100 THEN 'tb' ELSE 'tc' END,
                    '2025-01-15 06:00:00+00'::timestamptz + i * interval '1 second',
                    CASE i % 3 WHEN 0 THEN 'x' WHEN 1 THEN 'y' ELSE 'z' END,
                    (i * 7) % 50
               FROM generate_series(1, 120) i");
        run("CREATE TABLE rls_ref AS SELECT * FROM rls_events");
        let part = one_text(
            "SELECT partition_name FROM deltax.deltax_partition_info('rls_events')
              WHERE range_start <= '2025-01-15 12:00:00+00'::timestamptz
                AND range_end > '2025-01-15 12:00:00+00'::timestamptz",
        );
        for t in ["rls_events", part.as_str()] {
            run(&format!("ALTER TABLE {t} ENABLE ROW LEVEL SECURITY"));
            run(&format!("ALTER TABLE {t} FORCE ROW LEVEL SECURITY"));
            run(&format!(
                "CREATE POLICY tenant_isolation ON {t}
                     USING (tenant_id = current_setting('app.current_tenant_id', true))"
            ));
        }
        run("SELECT deltax.deltax_enable_compression('rls_events',
                 segment_by => ARRAY['tenant_id'],
                 order_by => ARRAY['tenant_id', 'created_at'])");
        run("SET LOCAL pg_deltax.mock_now = '2025-01-20 00:00:00+00'");
        run(&format!(
            "SELECT deltax.deltax_compress_partition('{part}')"
        ));
        assert_eq!(
            one_text(&format!("SELECT count(*)::text FROM {part}")),
            "120",
            "fixture: superuser sees every row of the compressed partition"
        );

        // The role of the application: bound by the policy. The other one
        // bypasses it.
        run("CREATE ROLE rls_app NOLOGIN");
        run("CREATE ROLE rls_bypass NOLOGIN BYPASSRLS");
        for r in ["rls_app", "rls_bypass"] {
            run(&format!(
                "GRANT USAGE ON SCHEMA public, deltax, _deltax_compressed TO {r}"
            ));
            run(&format!(
                "GRANT SELECT ON ALL TABLES IN SCHEMA public, deltax, _deltax_compressed TO {r}"
            ));
        }
        run("REVOKE ALL ON rls_ref FROM rls_app, rls_bypass");
        part
    }

    /// The aggregate forms that take a fast path, each over a WHERE on the
    /// range. The aggregate sits alone at the root of a (sub)query's target
    /// list: with a cast or an operator around it the planner hands the query
    /// back to PostgreSQL and the fast paths are never tried. `{T}` is the compressed table, `{W}` the extra condition the
    /// oracle needs to see what the policy lets through.
    fn forms(part: &str) -> Vec<(String, String)> {
        let mut v: Vec<(&str, String)> = vec![
            ("count over the range (DeltaXCount)",
             format!("SELECT (SELECT count(*) FROM {{T}} WHERE {RANGE} {{W}})::text")),
            ("count with no WHERE (DeltaXCount)",
             "SELECT (SELECT count(*) FROM {T} WHERE true {W})::text".to_string()),
            ("min/max of the time column (DeltaXMinMax)",
             format!("SELECT (SELECT min(created_at) FROM {{T}} WHERE {RANGE} {{W}})::text || '/' ||
                      (SELECT max(created_at) FROM {{T}} WHERE {RANGE} {{W}})::text")),
            ("group by the segment_by column (DeltaXAgg)",
             format!("SELECT string_agg(tenant_id || ':' || c, ',' ORDER BY tenant_id) FROM
                      (SELECT tenant_id, count(*) c FROM {{T}} WHERE {RANGE} {{W}} GROUP BY tenant_id) g")),
            ("sum and avg by kind (DeltaXAgg)",
             format!("SELECT string_agg(kind || ':' || s || ':' || a, ',' ORDER BY kind) FROM
                      (SELECT kind, sum(amount) s, round(avg(amount), 4) a FROM {{T}} WHERE {RANGE} {{W}} GROUP BY kind) g")),
            ("count(distinct) (DeltaXAgg)",
             format!("SELECT (SELECT count(DISTINCT tenant_id) FROM {{T}} WHERE {RANGE} {{W}})::text")),
        ];
        // The same shapes straight on the partition (it has its own policy).
        v.push((
            "count on the partition",
            format!("SELECT (SELECT count(*) FROM {part} WHERE {RANGE} {{W}})::text"),
        ));
        v.into_iter()
            .map(|(l, q)| (l.to_string(), q.replace("{T}", "rls_events")))
            .collect()
    }

    /// What `q` returns on the oracle for the rows the policy lets through
    /// (`tenant` = the setting of `app.current_tenant_id`, None = unset).
    fn oracle(q: &str, part: &str, tenant: Option<&str>) -> String {
        let w = match tenant {
            Some(t) => format!("AND tenant_id = '{t}'"),
            None => "AND false".to_string(),
        };
        let q = q
            .replace("{W}", &w)
            .replace(part, "rls_ref")
            .replace("rls_events", "rls_ref");
        run("RESET ROLE");
        one_text(&q)
    }

    fn as_app(q: &str, tenant: Option<&str>) -> String {
        run("RESET ROLE");
        run("RESET app.current_tenant_id");
        if let Some(t) = tenant {
            run(&format!("SET LOCAL app.current_tenant_id = '{t}'"));
        }
        run("SET LOCAL ROLE rls_app");
        let r = one_text(&q.replace("{W}", ""));
        run("RESET ROLE");
        r
    }

    /// FB-0470: every aggregate over the compressed table, by a role bound by
    /// the policy, equals the oracle filtered by the tenant, and is empty when
    /// the tenant is not set. Red before the fix: the count over the range
    /// returned 120, the group by listed all three tenants.
    #[pg_test]
    fn aggregates_honour_row_level_security() {
        let part = setup();
        for (label, q) in forms(&part) {
            for tenant in [Some("ta"), Some("tb"), Some("tc"), Some("nobody"), None] {
                let want = oracle(&q, &part, tenant);
                let got = as_app(&q, tenant);
                assert_eq!(got, want, "{label}, tenant {tenant:?}");
            }
        }
    }

    /// The fast paths stay where no policy binds the role: the plan of a
    /// superuser and of a BYPASSRLS role still names them, and the answer is
    /// every tenant's rows. The role bound by the policy gets the plain
    /// PostgreSQL plan, which applies the policy.
    #[pg_test]
    fn fast_paths_stay_for_roles_the_policy_does_not_bind() {
        let part = setup();
        let count_q = format!("SELECT count(*) FROM rls_events WHERE {RANGE}");
        let agg_q =
            format!("SELECT tenant_id, count(*) FROM rls_events WHERE {RANGE} GROUP BY tenant_id");
        let minmax_q =
            format!("SELECT min(created_at), max(created_at) FROM rls_events WHERE {RANGE}");

        for (who, set_role) in [
            ("superuser", ""),
            ("BYPASSRLS role", "SET LOCAL ROLE rls_bypass"),
        ] {
            if !set_role.is_empty() {
                run(set_role);
            }
            assert!(
                explain(&count_q).contains("DeltaXCount"),
                "{who}: {}",
                explain(&count_q)
            );
            assert!(
                explain(&minmax_q).contains("DeltaXMinMax"),
                "{who}: {}",
                explain(&minmax_q)
            );
            assert!(
                explain(&agg_q).contains("DeltaXAgg"),
                "{who}: {}",
                explain(&agg_q)
            );
            assert_eq!(
                one_text(&format!("SELECT count(*)::text FROM {part} WHERE {RANGE}")),
                "120",
                "{who} sees every tenant"
            );
            run("RESET ROLE");
        }

        run("SET LOCAL ROLE rls_app");
        run("SET LOCAL app.current_tenant_id = 'tb'");
        for (label, q) in [
            ("count", &count_q),
            ("min/max", &minmax_q),
            ("group by", &agg_q),
        ] {
            let plan = explain(q);
            for fast in ["DeltaXCount", "DeltaXMinMax", "DeltaXAgg"] {
                assert!(
                    !plan.contains(fast),
                    "{label} for the bound role must not use {fast}:\n{plan}"
                );
            }
            assert!(
                plan.contains("DeltaX"),
                "{label} still scans the compressed data:\n{plan}"
            );
        }
        run("RESET ROLE");
    }
}
