"""Integration tests for ORDER BY on an aggregate that is not in the SELECT list.

FB-0297 (part B): `SELECT g, sum(a) ... GROUP BY g ORDER BY count(*) DESC`
keeps `count(*)` as a resjunk target entry. DeltaXAgg skipped it when it
classified the aggregates, but PostgreSQL still expects the scan to produce
it, so the output map named an aggregate that was never computed and the
query failed with `index out of bounds: the len is 1 but the index is 1`.
DeltaXAgg now hands those queries back to PostgreSQL; an ORDER BY aggregate
that the SELECT list already has keeps its DeltaXAgg / Top-N path.

The TopN aggregate fallback also matched `sum(a)` with `sum(b)` by function
alone; it now compares the whole Aggref.

These live here and not in the pgrx suite: PostgreSQL's own Aggregate over a
DeltaX row scan aborts the backend on cassert builds of PostgreSQL 18
(`Assert(isnull == NULL)` in EEOP_DONE_NO_RETURN), which is a separate defect.

Every shape is compared with an uncompressed reference table holding the
same rows. The groups are built so that ordering by count(*), by sum(a) and
by sum(b) all give a different order:

    group  rows  sum(a)  sum(b)
    g0      40     400     120
    g1      30     600      30
    g2      20     100     600
    g3      10     120      90
"""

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
        for i in range(rows):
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


def test_order_by_count_star_not_in_select(db):
    # The query of the ticket: one aggregate selected, another one ordered by.
    _seed(db)
    sql = "SELECT grp, sum(a) FROM {t} GROUP BY grp ORDER BY count(*) DESC, grp LIMIT 3"
    got, want = _both(db, sql)
    assert got == want
    assert [g for g, _ in want] == ["g0", "g1", "g2"]


def test_order_by_count_star_single_key_with_limit(db):
    # One sort key plus LIMIT is the shape Top-N looks at.
    _seed(db)
    sql = "SELECT grp, sum(a) FROM {t} GROUP BY grp ORDER BY count(*) DESC LIMIT 3"
    got, want = _both(db, sql)
    assert got == want
    assert [g for g, _ in want] == ["g0", "g1", "g2"]


def test_order_by_other_sum_same_function(db):
    # sum(b) is not sum(a): matching on the function alone took one for the
    # other. Ordering by sum(b) gives g2, g0, g3, by sum(a) g1, g0, g3.
    _seed(db)
    sql = "SELECT grp, sum(a) FROM {t} GROUP BY grp ORDER BY sum(b) DESC LIMIT 3"
    got, want = _both(db, sql)
    assert got == want
    assert [g for g, _ in want] == ["g2", "g0", "g3"]
    by_a, _ = _both(
        db, "SELECT grp, sum(a) FROM {t} GROUP BY grp ORDER BY sum(a) DESC LIMIT 3"
    )
    assert [g for g, _ in by_a] == ["g1", "g0", "g3"]


def test_order_by_aggregate_not_in_select_without_limit(db):
    _seed(db)
    sql = "SELECT grp, sum(a) FROM {t} GROUP BY grp ORDER BY sum(b) DESC"
    got, want = _both(db, sql)
    assert got == want
    assert [g for g, _ in want] == ["g2", "g0", "g3", "g1"]


def test_order_by_aggregate_not_in_select_asc(db):
    _seed(db)
    sql = "SELECT grp, count(*) FROM {t} GROUP BY grp ORDER BY sum(b), grp"
    got, want = _both(db, sql)
    assert got == want
    assert [g for g, _ in want] == ["g1", "g3", "g0", "g2"]


def test_order_by_aggregate_next_to_two_selected_sums(db):
    # The selected aggregates are not the ordered one: the scan used to
    # fail with "the len is 2 but the index is 2".
    _seed(db)
    sql = (
        "SELECT grp, sum(a), sum(b) FROM {t} GROUP BY grp "
        "ORDER BY count(*) DESC LIMIT 3"
    )
    got, want = _both(db, sql)
    assert got == want


def test_order_by_aggregate_with_filter_in_select(db):
    _seed(db)
    sql = (
        "SELECT grp, sum(a) FILTER (WHERE b > 2) FROM {t} GROUP BY grp "
        "ORDER BY count(*) DESC LIMIT 3"
    )
    got, want = _both(db, sql)
    assert got == want


def test_order_by_aggregate_of_the_select_list_stays_on_deltaxagg(db):
    # The narrow rule: when the ORDER BY aggregate is the one the SELECT list
    # has, the query is not handed back to PostgreSQL.
    _seed(db)
    for sql, order in [
        (
            "SELECT grp, count(*) FROM {t} GROUP BY grp ORDER BY count(*) DESC LIMIT 3",
            ["g0", "g1", "g2"],
        ),
        (
            "SELECT grp, sum(a) FROM {t} GROUP BY grp ORDER BY sum(a) DESC LIMIT 3",
            ["g1", "g0", "g3"],
        ),
        (
            "SELECT grp, sum(a), count(*) FROM {t} GROUP BY grp "
            "ORDER BY count(*) DESC LIMIT 3",
            ["g0", "g1", "g2"],
        ),
    ]:
        got, want = _both(db, sql)
        assert got == want
        assert [r[0] for r in want] == order
        plan = _plan(db, sql)
        assert "DeltaXAgg" in plan, f"expected DeltaXAgg for {sql}, got:\n{plan}"
