"""GROUP BY / ORDER BY shapes DeltaXAgg cannot reproduce, handed to PostgreSQL.

Four defects of the planner hook, all silent wrong results on a compressed
table, all fixed the same way (DeltaXAgg declines, PostgreSQL plans the query):

1. `date_trunc('day' | 'hour', <timestamptz>)` and `extract(hour | minute | dow
   FROM <timestamptz>)` as a GROUP BY key were computed in UTC by the executor
   (`div_euclid` on the epoch microseconds). The groups came out cut at
   21:00-to-21:00 in America/Sao_Paulo. Only sessions whose TimeZone has a zero
   offset keep the DeltaXAgg path for those units; `date_trunc` below an hour,
   `extract(second | epoch)` and `timestamp` (without zone) columns do not
   depend on the zone and keep it.
2. GROUPING SETS, ROLLUP and CUBE: only the plain GROUP BY rows came back, with
   no subtotal rows.
3. ORDER BY on an expression without an aggregate that is not a GROUP BY key
   (`length(g)`, `-a`, `a % 7`) came back in the wrong order: `add_agg_path`
   maps such a target entry to group column 0.
4. Two GROUP BY keys that apply the same function to the same column
   (`date_trunc('day', ts), date_trunc('hour', ts)`) were matched to the target
   list by function and column alone, so both carried the first key's value.

Each shape is compared with an uncompressed reference table holding the same
rows, and a control proves that the simple form still runs on DeltaXAgg.

These live here and not in the pgrx suite: PostgreSQL's own Aggregate over a
DeltaX row scan aborts the backend on cassert builds of PostgreSQL 18
(`Assert(isnull == NULL)` in EEOP_DONE_NO_RETURN), which is a separate defect.

    group  rows  a   b
    g       40  10   3
    gg      30  20   1
    ggg     20   5  30
    gggg    10  12   9

The rows are 10 minutes apart from 00:30 UTC, so a session in America/Sao_Paulo
sees the day change at 03:00 UTC and one in Asia/Kolkata sees the hours shifted
by half an hour.
"""

import pytest

_GROUPS = [
    # (name, rows, a per row, b per row)
    ("g", 40, 10, 3),
    ("gg", 30, 20, 1),
    ("ggg", 20, 5, 30),
    ("gggg", 10, 12, 9),
]


def _seed(db):
    from datetime import datetime, timedelta, timezone

    for t in ("gk_t", "gk_t_ref"):
        db.execute(
            f"CREATE TABLE {t} ("
            "  ts TIMESTAMPTZ NOT NULL,"
            "  ts_local TIMESTAMP NOT NULL,"
            "  seg INT NOT NULL,"
            "  grp TEXT NOT NULL,"
            "  a INT NOT NULL,"
            "  b INT NOT NULL"
            ")"
        )
    db.execute("SELECT deltax.deltax_create_table('gk_t', 'ts', '1 day', 1)")
    db.execute(
        "SELECT deltax.deltax_enable_compression('gk_t', "
        "  segment_by => ARRAY['seg'], order_by => ARRAY['seg', 'ts'])"
    )
    db.commit()

    today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    start = today + timedelta(minutes=30)
    n = 0
    for name, rows, a, b in _GROUPS:
        for _ in range(rows):
            ts = start + timedelta(minutes=10 * n)
            n += 1
            params = (ts, ts.replace(tzinfo=None), n % 2, name, a, b)
            for t in ("gk_t", "gk_t_ref"):
                db.execute(
                    f"INSERT INTO {t} (ts, ts_local, seg, grp, a, b) "
                    "VALUES (%s, %s, %s, %s, %s, %s)",
                    params,
                )
    db.commit()

    for (name,) in db.execute(
        "SELECT partition_name FROM deltax.deltax_partition_info('gk_t') "
        "ORDER BY range_start"
    ).fetchall():
        if db.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0] > 0:
            db.execute("SELECT deltax.deltax_compress_partition(%s)", (name,))
    db.commit()

    db.rollback()
    db.autocommit = True
    db.execute("ANALYZE gk_t")
    db.autocommit = False


def _both(db, sql):
    got = db.execute(sql.format(t="gk_t")).fetchall()
    want = db.execute(sql.format(t="gk_t_ref")).fetchall()
    return got, want


def _plan(db, sql):
    rows = db.execute("EXPLAIN (COSTS OFF) " + sql.format(t="gk_t")).fetchall()
    return "\n".join(r[0] for r in rows)


def _on_deltaxagg(db, sql):
    got, want = _both(db, sql)
    assert got == want, sql
    plan = _plan(db, sql)
    assert "DeltaXAgg" in plan, f"expected DeltaXAgg for {sql}, got:\n{plan}"


# --- 1. the session's time zone ---------------------------------------------

_ZONE_DEPENDENT = {
    "date_trunc_day": "SELECT date_trunc('day', ts), count(*) FROM {t} GROUP BY 1 ORDER BY 1",
    "date_trunc_hour": "SELECT date_trunc('hour', ts), count(*) FROM {t} GROUP BY 1 ORDER BY 1",
    "extract_hour": "SELECT extract(hour FROM ts), count(*) FROM {t} GROUP BY 1 ORDER BY 1",
    "extract_minute": "SELECT extract(minute FROM ts), count(*) FROM {t} GROUP BY 1 ORDER BY 1",
    "extract_dow": "SELECT extract(dow FROM ts), count(*) FROM {t} GROUP BY 1 ORDER BY 1",
    "day_with_other_columns": (
        "SELECT date_trunc('day', ts), grp, sum(a) FROM {t} GROUP BY 1, 2 ORDER BY 1, 2"
    ),
}


@pytest.mark.parametrize("zone", ["America/Sao_Paulo", "Asia/Kolkata"])
@pytest.mark.parametrize("name", sorted(_ZONE_DEPENDENT))
def test_zone_dependent_group_key_follows_the_session_time_zone(db, name, zone):
    _seed(db)
    db.execute(f"SET TimeZone = '{zone}'")
    got, want = _both(db, _ZONE_DEPENDENT[name])
    assert got == want


def test_day_groups_differ_between_zones(db):
    # The fixture does cross a day in Sao_Paulo, so the test above is not
    # trivially true: two groups there, one in UTC.
    _seed(db)
    sql = "SELECT date_trunc('day', ts), count(*) FROM {t} GROUP BY 1 ORDER BY 1"
    db.execute("SET TimeZone = 'UTC'")
    _, in_utc = _both(db, sql)
    db.execute("SET TimeZone = 'America/Sao_Paulo'")
    _, in_sp = _both(db, sql)
    assert len(in_utc) == 1
    assert len(in_sp) == 2


@pytest.mark.parametrize("name", sorted(_ZONE_DEPENDENT))
def test_zone_dependent_group_key_stays_on_deltaxagg_in_utc(db, name):
    _seed(db)
    db.execute("SET TimeZone = 'UTC'")
    _on_deltaxagg(db, _ZONE_DEPENDENT[name])


_ZONE_FREE = {
    "date_trunc_minute": "SELECT date_trunc('minute', ts), count(*) FROM {t} GROUP BY 1 ORDER BY 1",
    "date_trunc_second": "SELECT date_trunc('second', ts), count(*) FROM {t} GROUP BY 1 ORDER BY 1",
    "extract_second": "SELECT extract(second FROM ts), count(*) FROM {t} GROUP BY 1 ORDER BY 1",
    "extract_epoch": "SELECT extract(epoch FROM ts), count(*) FROM {t} GROUP BY 1 ORDER BY 1",
    "timestamp_without_zone_day": (
        "SELECT date_trunc('day', ts_local), count(*) FROM {t} GROUP BY 1 ORDER BY 1"
    ),
    "timestamp_without_zone_hour": (
        "SELECT extract(hour FROM ts_local), count(*) FROM {t} GROUP BY 1 ORDER BY 1"
    ),
}


@pytest.mark.parametrize("name", sorted(_ZONE_FREE))
def test_zone_free_group_key_stays_on_deltaxagg_in_any_zone(db, name):
    _seed(db)
    db.execute("SET TimeZone = 'America/Sao_Paulo'")
    _on_deltaxagg(db, _ZONE_FREE[name])


# --- 2. grouping sets -------------------------------------------------------

_GROUPING_SETS = {
    "rollup": "SELECT grp, count(*) FROM {t} GROUP BY ROLLUP(grp) ORDER BY grp NULLS LAST",
    "grouping_sets": (
        "SELECT grp, count(*) FROM {t} GROUP BY GROUPING SETS ((grp), ()) "
        "ORDER BY grp NULLS LAST"
    ),
    "cube": (
        "SELECT seg, grp, count(*) FROM {t} GROUP BY CUBE(seg, grp) "
        "ORDER BY seg NULLS LAST, grp NULLS LAST"
    ),
    "rollup_with_sum": (
        "SELECT grp, seg, sum(a) FROM {t} GROUP BY ROLLUP(grp, seg) "
        "ORDER BY grp NULLS LAST, seg NULLS LAST"
    ),
}


@pytest.mark.parametrize("name", sorted(_GROUPING_SETS))
def test_grouping_sets_give_the_subtotal_rows(db, name):
    _seed(db)
    got, want = _both(db, _GROUPING_SETS[name])
    assert got == want


def test_rollup_has_the_total_row(db):
    _seed(db)
    got, _ = _both(
        db, "SELECT grp, count(*) FROM {t} GROUP BY ROLLUP(grp) ORDER BY grp NULLS LAST"
    )
    assert got[-1] == (None, 100)
    assert len(got) == 5


def test_plain_group_by_stays_on_deltaxagg(db):
    _seed(db)
    _on_deltaxagg(db, "SELECT grp, count(*) FROM {t} GROUP BY grp ORDER BY grp")
    _on_deltaxagg(db, "SELECT grp, seg, sum(a) FROM {t} GROUP BY grp, seg ORDER BY grp, seg")


# --- 3. ORDER BY an expression that is not a GROUP BY key --------------------

_ORDER_EXPR = {
    "length_of_group": (
        "SELECT grp, count(*) FROM {t} GROUP BY grp ORDER BY length(grp) DESC",
        ["gggg", "ggg", "gg", "g"],
    ),
    "negated_group": (
        "SELECT a, count(*) FROM {t} GROUP BY a ORDER BY -a",
        [20, 12, 10, 5],
    ),
    "modulo_group": (
        "SELECT a, count(*) FROM {t} GROUP BY a ORDER BY a % 7, a",
        [10, 5, 12, 20],
    ),
    "upper_group": (
        "SELECT grp, count(*) FROM {t} GROUP BY grp ORDER BY upper(grp) DESC",
        ["gggg", "ggg", "gg", "g"],
    ),
    "concatenated_group": (
        "SELECT grp, sum(b) FROM {t} GROUP BY grp ORDER BY grp || 'x'",
        ["gggg", "ggg", "gg", "g"],
    ),
}


@pytest.mark.parametrize("name", sorted(_ORDER_EXPR))
def test_order_by_expression_of_the_group_key(db, name):
    _seed(db)
    sql, order = _ORDER_EXPR[name]
    got, want = _both(db, sql)
    assert got == want
    assert [r[0] for r in want] == order


def test_order_by_the_group_key_itself_stays_on_deltaxagg(db):
    _seed(db)
    for sql in [
        "SELECT a, count(*) FROM {t} GROUP BY a ORDER BY a DESC",
        "SELECT count(*) FROM {t} GROUP BY a ORDER BY a",  # resjunk GROUP BY key
        "SELECT grp, count(*) FROM {t} GROUP BY grp ORDER BY count(*) DESC, grp",
    ]:
        _on_deltaxagg(db, sql)


# --- 4. two keys with the same function on the same column -------------------


_SAME_FUNCTION = {
    "two_date_trunc_in_select": (
        "SELECT date_trunc('day', ts), date_trunc('hour', ts), count(*) FROM {t} "
        "GROUP BY 1, 2 ORDER BY 1, 2"
    ),
    "two_date_trunc_in_group_by": (
        "SELECT date_trunc('day', ts), count(*) FROM {t} "
        "GROUP BY date_trunc('day', ts), date_trunc('hour', ts) ORDER BY 1"
    ),
    "two_extract": (
        "SELECT extract(hour FROM ts), extract(minute FROM ts), count(*) FROM {t} "
        "GROUP BY 1, 2 ORDER BY 1, 2"
    ),
    "two_date_trunc_with_a_column": (
        "SELECT grp, date_trunc('minute', ts), date_trunc('second', ts), count(*) FROM {t} "
        "GROUP BY 1, 2, 3 ORDER BY 1, 2, 3"
    ),
}


@pytest.mark.parametrize("name", sorted(_SAME_FUNCTION))
def test_two_keys_with_the_same_function_on_the_same_column(db, name):
    _seed(db)
    db.execute("SET TimeZone = 'UTC'")
    got, want = _both(db, _SAME_FUNCTION[name])
    assert got == want


def test_one_key_per_function_and_column_stays_on_deltaxagg(db):
    _seed(db)
    db.execute("SET TimeZone = 'UTC'")
    for sql in [
        "SELECT date_trunc('hour', ts), count(*) FROM {t} GROUP BY 1 ORDER BY 1",
        "SELECT date_trunc('hour', ts), extract(minute FROM ts), count(*) FROM {t} "
        "GROUP BY 1, 2 ORDER BY 1, 2",
        "SELECT date_trunc('day', ts), date_trunc('day', ts_local), count(*) FROM {t} "
        "GROUP BY 1, 2 ORDER BY 1, 2",
    ]:
        _on_deltaxagg(db, sql)


# --- 5. a by-reference constant in the SELECT list ---------------------------


def test_text_constant_in_select_list_is_planned_by_postgresql(db):
    # `add_agg_path` wrote the constant's datum into the plan as an integer:
    # for text that is the address of the planner's copy, which a cached plan
    # reads after the memory is gone. The query goes to PostgreSQL.
    _seed(db)
    sql = "SELECT 'lit'::text, grp, count(*) FROM {t} GROUP BY grp ORDER BY grp"
    got, want = _both(db, sql)
    assert got == want
    assert "DeltaXAgg" not in _plan(db, sql)

    # Server-side prepared statement, generic plan, run again and again.
    db.execute("SET plan_cache_mode = force_generic_plan")
    for _ in range(8):
        assert db.execute(sql.format(t="gk_t"), prepare=True).fetchall() == want


def test_by_value_and_null_constants_in_select_list_stay_on_deltaxagg(db):
    _seed(db)
    for sql in [
        "SELECT 1, grp, count(*) FROM {t} GROUP BY grp ORDER BY grp",
        "SELECT true, grp, count(*) FROM {t} GROUP BY grp ORDER BY grp",
        "SELECT 2.5::float8, grp, count(*) FROM {t} GROUP BY grp ORDER BY grp",
    ]:
        _on_deltaxagg(db, sql)
    got, want = _both(
        db, "SELECT NULL::text, grp, count(*) FROM {t} GROUP BY grp ORDER BY grp"
    )
    assert got == want


_LITERAL = "literal-de-teste-" + "x" * 40
_TEXT_CONSTANT = f"SELECT '{_LITERAL}'::text AS k, grp, count(*) FROM {{t}} GROUP BY grp"


def test_text_constant_survives_a_cursor_fetched_in_a_later_message(db):
    # DECLARE plans in the MessageContext of its own message and copies the
    # plan; the FETCH comes in another message. The plan used to hold the
    # address of the constant in the planner's copy of the query, freed by
    # then: every row came back with k = ''. The plan is checked first so that
    # a regression fails here and does not run the freed-memory path.
    _seed(db)
    assert "DeltaXAgg" not in _plan(db, _TEXT_CONSTANT)
    want = db.execute(_TEXT_CONSTANT.format(t="gk_t_ref") + " ORDER BY grp").fetchall()
    busy = "SELECT 1 WHERE 1 IN (" + ",".join(str(i) for i in range(20000)) + ")"
    for _ in range(5):
        db.execute("DECLARE cur NO SCROLL CURSOR FOR " + _TEXT_CONSTANT.format(t="gk_t"))
        for _ in range(3):  # messages in between allocate and free memory
            db.execute(busy).fetchall()
        got = db.execute("FETCH ALL FROM cur").fetchall()
        db.execute("CLOSE cur")
        assert sorted(got) == want
        assert {k for k, _, _ in got} == {_LITERAL}


def test_text_constant_in_a_plpgsql_loop(db):
    # A plpgsql FOR loop keeps its plan across calls; the third call used to
    # return the constant wrong (and, in one run, took the backend down).
    _seed(db)
    assert "DeltaXAgg" not in _plan(db, _TEXT_CONSTANT)
    db.execute(
        "CREATE FUNCTION pg_temp.gk_text_constant() RETURNS SETOF text LANGUAGE plpgsql AS $$"
        " DECLARE r record;"
        " BEGIN FOR r IN " + _TEXT_CONSTANT.format(t="gk_t") + " LOOP RETURN NEXT r.k; END LOOP; END $$"
    )
    for _ in range(8):
        rows = db.execute("SELECT * FROM pg_temp.gk_text_constant()").fetchall()
        assert [r[0] for r in rows] == [_LITERAL] * 4


def test_order_by_collate_of_the_group_key(db):
    # `ORDER BY g COLLATE "C"` is not the GROUP BY key itself (a CollateExpr over
    # it): a resjunk entry that is neither an aggregate of the SELECT list nor a
    # GROUP BY key. It took the backend down (SIGSEGV) through DeltaXAgg.
    _seed(db)
    sql = 'SELECT grp, count(*) FROM {t} GROUP BY grp ORDER BY grp COLLATE "C"'
    assert "DeltaXAgg" not in _plan(db, sql)
    got, want = _both(db, sql)
    assert got == want

