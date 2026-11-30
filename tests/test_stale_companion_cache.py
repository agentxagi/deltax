"""A connection must notice that another session compressed a partition.

The planner caches, per backend, the companion table of each partition
(`COMPRESSED_CACHE`, `InvalidOid` for a partition that is not compressed). A
relcache callback drops it when another session changes the partition. The
callback used to be registered only by `get_meta_cols`, which the planner
never reaches for an uncompressed partition: a connection that had only read
uncompressed partitions kept `InvalidOid` for good, and after another session
compressed the partition (which truncates the heap) it read 0 rows, with no
error, and its `DELETE` went through as `DELETE 0` instead of being refused.
`cached_companion_for_rel` now registers the callback before it stores the
entry.
"""

import psycopg
import pytest

_ROWS = 600


def _seed(db):
    from datetime import datetime, timedelta, timezone

    db.execute(
        "CREATE TABLE stale_t ("
        "  ts TIMESTAMPTZ NOT NULL,"
        "  a TEXT NOT NULL,"
        "  v INT NOT NULL"
        ")"
    )
    db.execute("SELECT deltax.deltax_create_table('stale_t', 'ts', '1 day', 1)")
    db.execute(
        "SELECT deltax.deltax_enable_compression('stale_t', "
        "  segment_by => ARRAY['a'], order_by => ARRAY['a', 'ts'])"
    )
    db.commit()

    today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    start = today + timedelta(hours=1)
    for i in range(_ROWS):
        db.execute(
            "INSERT INTO stale_t (ts, a, v) VALUES (%s, %s, %s)",
            (start + timedelta(seconds=i), "a%d" % (i % 3), i % 7),
        )
    db.commit()

    part = None
    for (name,) in db.execute(
        "SELECT partition_name FROM deltax.deltax_partition_info('stale_t') "
        "ORDER BY range_start"
    ).fetchall():
        if db.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0] > 0:
            part = name
    db.commit()
    assert part is not None
    return part


@pytest.fixture()
def peer(db):
    """Factory of extra connections to the test database. They are closed before
    the `db` fixture drops the database, also when the test fails."""
    opened = []

    def connect():
        conn = psycopg.connect(db.info.dsn, password=db.info.password, autocommit=True)
        opened.append(conn)
        return conn

    yield connect
    for conn in opened:
        conn.close()


def _delete(conn):
    try:
        conn.execute("BEGIN")
        n = conn.execute("DELETE FROM stale_t WHERE v = 3").rowcount
        conn.execute("ROLLBACK")
        return f"DELETE {n}"
    except psycopg.Error as ex:
        conn.execute("ROLLBACK")
        return "ERROR: " + str(ex).splitlines()[0]


@pytest.mark.parametrize(
    "shape",
    [
        "SELECT count(*) FROM \"{part}\"",
        "SELECT count(*) FROM stale_t",
        "SELECT sum(c) FROM (SELECT a, count(*) c FROM \"{part}\" GROUP BY a) s",
    ],
    ids=["partition", "parent", "group_by"],
)
def test_connection_sees_a_partition_another_session_compressed(db, peer, shape):
    part = _seed(db)
    q = shape.format(part=part)
    b = peer()

    # B has only ever read an uncompressed partition.
    assert b.execute(q).fetchone()[0] == _ROWS

    # Another session compresses it (the heap is truncated).
    db.execute("SELECT deltax.deltax_compress_partition(%s)", (part,))
    db.commit()
    assert db.execute(q).fetchone()[0] == _ROWS  # the session that compressed

    fresh = peer()
    assert fresh.execute(q).fetchone()[0] == _ROWS
    assert b.execute(q).fetchone()[0] == _ROWS, "B kept the uncompressed partition cached"

    # B touches a compressed partition, then asks again: still right.
    b.execute("SELECT count(*) FROM stale_t WHERE ts >= now()").fetchone()
    assert b.execute(q).fetchone()[0] == _ROWS

    # And once the session decompresses it again.
    db.execute("SELECT deltax.deltax_decompress_partition(%s)", (part,))
    db.commit()
    assert b.execute(q).fetchone()[0] == _ROWS


def test_delete_is_still_refused_after_another_session_compressed(db, peer):
    part = _seed(db)
    b = peer()
    assert b.execute(f'SELECT count(*) FROM "{part}"').fetchone()[0] == _ROWS

    db.execute("SELECT deltax.deltax_compress_partition(%s)", (part,))
    db.commit()

    fresh = _delete(peer())
    assert fresh.startswith("ERROR: cannot DELETE from compressed partition"), fresh
    assert _delete(b) == fresh
