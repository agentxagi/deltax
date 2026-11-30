"""Integration tests for an aggregate inside an expression (DeltaXAgg).

`SELECT g, count(*) * 2 ... GROUP BY g` returned the wrong numbers from a
compressed table, no error: `add_agg_path` maps an OpExpr target entry to a
GROUP BY expression and, when none matches, falls back to group column 0, so
the scan emitted the first group key's Datum (a text pointer, 14 digits)
where the expression's integer belonged. `ORDER BY sum(x) + 1` sorted the
groups by those pointers. Production: `SELECT operation, count(*) * 2 ...
GROUP BY 1` over a month of `usage_events` summed to 24875019060146368; the
same query over a MATERIALIZED copy gave 1205202.

DeltaXAgg now hands every query back to PostgreSQL when an aggregate is not
the root of its target entry: arithmetic, COALESCE, CASE, functions, a cast
over the aggregate, in the SELECT list or in an ORDER BY key. A bare aggregate
at the root keeps its DeltaXAgg path. HAVING is covered by the HAVING parser,
which only accepts `Aggref <cmp> Const`; the HAVING tests pin that.

These live here and not in the pgrx suite: PostgreSQL's own Aggregate over a
DeltaX row scan aborts the backend on cassert builds of PostgreSQL 18
(`Assert(isnull == NULL)` in EEOP_DONE_NO_RETURN), which is a separate defect.

Every shape is compared with an uncompressed reference table holding the
same rows, in the exact order returned.

    group  rows  sum(a)  sum(b)  avg(a)
    g0      40     400     120   10.00
    g1      30     600      30   20.00
    g2      20     100     600    5.00
    g3      10     120      90   12.00
"""

import pytest

_GROUPS = [
    # (name, rows, a per row, b per row)
    ("g0", 40, 10, 3),
    ("g1", 30, 20, 1),
    ("g2", 20, 5, 30),
    ("g3", 10, 12, 9),
]


def _seed(db):
    from datetime import datetime, timedelta, timezone

    for t in ("agg_t", "agg_t_ref"):
        db.execute(
            f"CREATE TABLE {t} ("
            "  ts TIMESTAMPTZ NOT NULL,"
            "  seg INT NOT NULL,"
            "  grp TEXT NOT NULL,"
            "  a INT NOT NULL,"
            "  b INT NOT NULL"
            ")"
        )
    db.execute("SELECT deltax.deltax_create_table('agg_t', 'ts', '1 day', 1)")
    db.execute(
        "SELECT deltax.deltax_enable_compression('agg_t', "
        "  segment_by => ARRAY['seg'], order_by => ARRAY['seg', 'ts'])"
    )
    db.commit()

    today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    start = today + timedelta(hours=1)
    n = 0
    for name, rows, a, b in _GROUPS:
        for _ in range(rows):
            n += 1
            params = (start + timedelta(seconds=n), n % 2, name, a, b)
            for t in ("agg_t", "agg_t_ref"):
                db.execute(
                    f"INSERT INTO {t} (ts, seg, grp, a, b) VALUES (%s, %s, %s, %s, %s)",
                    params,
                )
    db.commit()

    for (name,) in db.execute(
        "SELECT partition_name FROM deltax.deltax_partition_info('agg_t') "
        "ORDER BY range_start"
    ).fetchall():
        if db.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0] > 0:
            db.execute("SELECT deltax.deltax_compress_partition(%s)", (name,))
    db.commit()

    db.rollback()
    db.autocommit = True
    db.execute("ANALYZE agg_t")
    db.autocommit = False


def _both(db, sql):
    got = db.execute(sql.format(t="agg_t")).fetchall()
    want = db.execute(sql.format(t="agg_t_ref")).fetchall()
    return got, want


def _plan(db, sql):
    rows = db.execute("EXPLAIN (COSTS OFF) " + sql.format(t="agg_t")).fetchall()
    return "\n".join(r[0] for r in rows)


# An aggregate that is not the root of its target entry.
_NESTED_IN_SELECT = {
    "sum_plus_const": "sum(a) + 1",
    "sum_times_const": "sum(a) * 2",
    "count_star_times_const": "count(*) * 2",
    "max_plus_const": "max(a) + 1",
    "sum_over_count": "sum(a) / count(*)",
    "sum_minus_sum": "sum(a) - sum(b)",
    "coalesce_sum": "COALESCE(sum(a), 0)",
    "case_on_count": "CASE WHEN count(*) > 25 THEN sum(a) ELSE 0 END",
    "round_avg": "round(avg(a), 2)",
    "count_times_one_over_sum": "count(*) * 1.0 / sum(a)",
    "abs_sum": "abs(sum(a))",
    "cast_sum_numeric": "sum(a)::numeric",
    "cast_sum_float8": "sum(a)::float8",
    "cast_count_text": "count(*)::text",
    "two_nested_in_one_entry": "sum(a) * 2 + count(*)",
}


@pytest.mark.parametrize("name", sorted(_NESTED_IN_SELECT))
def test_aggregate_inside_expression_in_select_list(db, name):
    _seed(db)
    sql = f"SELECT grp, {_NESTED_IN_SELECT[name]} FROM {{t}} GROUP BY grp ORDER BY grp"
    got, want = _both(db, sql)
    assert got == want


def test_expression_over_aggregate_next_to_a_bare_aggregate(db):
    # One entry is a bare aggregate, the next one wraps another: the whole
    # query goes to PostgreSQL, the bare one must not shift.
    _seed(db)
    sql = "SELECT grp, sum(a), count(*) * 2, max(b) FROM {t} GROUP BY grp ORDER BY grp"
    got, want = _both(db, sql)
    assert got == want
    assert want[0] == ("g0", 400, 80, 3)


_NESTED_IN_ORDER_BY = {
    "sum_plus_const_selected": ("sum(a)", "sum(a) + 1 DESC"),
    "coalesce_sum_selected": ("sum(a)", "COALESCE(sum(a), 0) DESC"),
    "sum_times_minus_one_selected": ("sum(a)", "sum(a) * -1"),
    "count_plus_const_not_selected": ("sum(a)", "count(*) + 1 DESC"),
    "abs_other_sum_not_selected": ("sum(a)", "abs(sum(b)) DESC"),
    "mod_count_not_selected": ("sum(a)", "count(*) % 7, grp"),
}


@pytest.mark.parametrize("name", sorted(_NESTED_IN_ORDER_BY))
def test_aggregate_inside_expression_in_order_by(db, name):
    _seed(db)
    select, order = _NESTED_IN_ORDER_BY[name]
    sql = f"SELECT grp, {select} FROM {{t}} GROUP BY grp ORDER BY {order}, grp"
    got, want = _both(db, sql)
    assert got == want


def test_order_by_expression_changes_the_order(db):
    # sum(a) + 1 DESC orders like sum(a): g1, g0, g3, g2. The scan used to
    # sort by the group key's pointer instead.
    _seed(db)
    got, want = _both(
        db, "SELECT grp, sum(a) FROM {t} GROUP BY grp ORDER BY sum(a) + 1 DESC, grp"
    )
    assert got == want
    assert [g for g, _ in want] == ["g1", "g0", "g3", "g2"]


_HAVING = {
    "sum_times_const": "sum(a) * 2 > 300",
    "coalesce_sum": "COALESCE(sum(a), 0) > 300",
    "count_plus_const": "count(*) + 1 > 25",
    "cast_sum_numeric": "sum(a)::numeric > 300",
    "or_of_two_aggregates": "count(*) > 35 OR sum(a) < 150",
    "aggregate_against_expression_of_aggregates": "count(*) > sum(a) / 20",
    "bare_and_nested": "count(*) > 15 AND sum(a) * 2 > 300",
}


@pytest.mark.parametrize("name", sorted(_HAVING))
def test_aggregate_inside_expression_in_having(db, name):
    _seed(db)
    sql = (
        f"SELECT grp, count(*) FROM {{t}} GROUP BY grp HAVING {_HAVING[name]} "
        "ORDER BY grp"
    )
    got, want = _both(db, sql)
    assert got == want


def test_bare_aggregates_stay_on_deltaxagg(db):
    # The rule is on the root of the target entry: a bare Aggref (also with
    # an ORDER BY key that is the same aggregate, and a HAVING of the form
    # Aggref <cmp> Const) keeps its DeltaXAgg path.
    _seed(db)
    for sql in [
        "SELECT grp, sum(a) FROM {t} GROUP BY grp ORDER BY grp",
        "SELECT grp, sum(a), count(*) FROM {t} GROUP BY grp ORDER BY grp",
        "SELECT grp, avg(a) FROM {t} GROUP BY grp ORDER BY grp",
        "SELECT grp, min(ts), max(ts) FROM {t} GROUP BY grp ORDER BY grp",
        "SELECT grp, sum(a) FROM {t} GROUP BY grp ORDER BY sum(a) DESC LIMIT 3",
        "SELECT grp, sum(a), count(*) FROM {t} GROUP BY grp ORDER BY count(*) DESC LIMIT 3",
        "SELECT grp, count(*) FROM {t} GROUP BY grp HAVING count(*) > 15 ORDER BY grp",
    ]:
        got, want = _both(db, sql)
        assert got == want, sql
        plan = _plan(db, sql)
        assert "DeltaXAgg" in plan, f"expected DeltaXAgg for {sql}, got:\n{plan}"
