//! Catalog reads with the privileges of the catalog's owner (FB-0474).
//!
//! The planner, the scan and the DDL hook read `deltax.deltax_partition` and
//! `deltax.deltax_deltatable` through SPI, and SPI checks table privileges for
//! the user running the query. So every role that may read a compressed table
//! needed SELECT on the two catalog tables, and with it saw what they hold for
//! all tenants: `column_valcounts` (value counts of session_id, hook_name,
//! injected_paths...), `column_valmap`, `column_minmax`, `column_ndistinct`.
//! The companion tables (`_deltax_compressed.*`) are read by heap access with
//! no ACL check, which is why only the catalog needed the grant.
//!
//! `as_owner` runs a catalog read as the owner of `deltax.deltax_partition`,
//! the way PostgreSQL runs index expressions during VACUUM or ANALYZE
//! (`SetUserIdAndSecContext` with `SECURITY_RESTRICTED_OPERATION`, and
//! `RestrictSearchPath` so a caller's `search_path` cannot shadow an operator
//! or function the owner then executes). A caller needs no privilege on the
//! catalog; the grant can be revoked. Only the read sites of the query path
//! use it, and each runs a fixed query whose inputs are bound parameters: no
//! user expression is ever evaluated while the owner's identity is active.

use pgrx::pg_sys;
use std::cell::Cell;

thread_local! {
    /// Owner of `deltax.deltax_partition`, looked up once per backend.
    static CATALOG_OWNER: Cell<Option<pg_sys::Oid>> = const { Cell::new(None) };
}

/// Forgets the cached owner, so that a test can make the next catalog read look
/// it up again (the lookup is the first thing such a read does in a backend).
#[cfg(any(test, feature = "pg_test"))]
pub(crate) fn forget_owner() {
    CATALOG_OWNER.with(|c| c.set(None));
}

fn catalog_owner() -> pg_sys::Oid {
    if let Some(owner) = CATALOG_OWNER.with(|c| c.get()) {
        return owner;
    }
    // pg_class and pg_namespace are readable by every role, and the lookup
    // is by name: it needs no privilege on the deltax schema. It runs with the
    // caller's identity and search_path, hence the schema-qualified operators:
    // an operator planted ahead of pg_catalog could otherwise pick the row, and
    // so the identity the catalog reads then run as.
    let owner = pgrx::Spi::get_one::<pg_sys::Oid>(
        "SELECT c.relowner FROM pg_catalog.pg_class c \
           JOIN pg_catalog.pg_namespace n ON n.oid OPERATOR(pg_catalog.=) c.relnamespace \
          WHERE n.nspname OPERATOR(pg_catalog.=) 'deltax' \
            AND c.relname OPERATOR(pg_catalog.=) 'deltax_partition'",
    )
    .ok()
    .flatten()
    .unwrap_or(pg_sys::InvalidOid);
    if owner != pg_sys::InvalidOid {
        CATALOG_OWNER.with(|c| c.set(Some(owner)));
    }
    owner
}

/// Restores the user, the security context and the GUC nest level on every
/// exit, an error unwinding through the closure included.
struct Restore {
    userid: pg_sys::Oid,
    sec_context: ::core::ffi::c_int,
    nest_level: ::core::ffi::c_int,
}

impl Drop for Restore {
    fn drop(&mut self) {
        unsafe {
            pg_sys::AtEOXact_GUC(false, self.nest_level);
            pg_sys::SetUserIdAndSecContext(self.userid, self.sec_context);
        }
    }
}

/// Run `f` with the privileges of the catalog's owner. A call by the owner
/// itself (a superuser running a maintenance function) changes nothing.
pub(crate) fn as_owner<R>(f: impl FnOnce() -> R) -> R {
    unsafe {
        let mut userid = pg_sys::InvalidOid;
        let mut sec_context: ::core::ffi::c_int = 0;
        pg_sys::GetUserIdAndSecContext(&mut userid, &mut sec_context);
        let owner = catalog_owner();
        if owner == pg_sys::InvalidOid || owner == userid {
            return f();
        }
        // Same order as PostgreSQL's own maintenance code: identity first,
        // then the GUC level that the restricted search_path lives in.
        pg_sys::SetUserIdAndSecContext(
            owner,
            sec_context | pg_sys::SECURITY_RESTRICTED_OPERATION as ::core::ffi::c_int,
        );
        let _restore = Restore {
            userid,
            sec_context,
            nest_level: pg_sys::NewGUCNestLevel(),
        };
        pg_sys::RestrictSearchPath();
        f()
    }
}

/// `Spi::connect` whose queries run as the catalog's owner.
pub(crate) fn connect<R>(f: impl FnOnce(&pgrx::spi::SpiClient<'_>) -> R) -> R {
    as_owner(|| pgrx::Spi::connect(f))
}
