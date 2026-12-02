"""SQLite-backed pool state.

All mutations run inside ``BEGIN IMMEDIATE`` transactions.  SQLite grants
the write lock to one connection at a time, so a shrink submitted from one
tab and an acquisition submitted from another are serialised: the second
one validates against the state committed by the first.  A request that
would break the completion order commits no state change at all (capacity
and allocations are untouched); only a rejected audit row is appended.
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from dataclasses import replace
from pathlib import Path
from typing import Callable, Iterator, Optional

from .safety import Build, Capacity, diagnose_unsafe, find_completion_order

DEFAULT_CAPACITY = Capacity(slots=8, licenses=6)

SCHEMA_VERSION = 1

SAMPLE_BUILDS = [
    # name, peak_slots, peak_licenses, alloc_slots, alloc_licenses
    ("fpga-dsp-core", 4, 3, 2, 1),
    ("fpga-video-pipe", 3, 3, 1, 2),
    ("fpga-crypto-accel", 2, 2, 1, 1),
]


class PoolError(Exception):
    """A request that cannot be accepted."""

    def __init__(self, message: str, detail: Optional[dict] = None):
        super().__init__(message)
        self.message = message
        self.detail = detail or {}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _iso_from_epoch(epoch: int) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(
        self,
        path: str | Path,
        clock: Optional[Callable[[], float]] = None,
    ):
        """Open (or create) the pool database and migrate old databases.

        ``clock`` returns epoch seconds and is injectable so tests can make
        metred durations deterministic.  Metering stores integer seconds: a
        build holding ``s`` slots and ``l`` licences for ``d`` whole seconds
        accrues ``s*d`` slot-seconds and ``l*d`` licence-seconds.
        """
        self.path = str(path)
        self._clock = clock or time.time
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS pool (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    slots INTEGER NOT NULL CHECK (slots >= 0),
                    licenses INTEGER NOT NULL CHECK (licenses >= 0)
                );
                CREATE TABLE IF NOT EXISTS builds (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    build_ref INTEGER,
                    name TEXT NOT NULL,
                    peak_slots INTEGER NOT NULL CHECK (peak_slots >= 0),
                    peak_licenses INTEGER NOT NULL CHECK (peak_licenses >= 0),
                    alloc_slots INTEGER NOT NULL DEFAULT 0 CHECK (alloc_slots >= 0),
                    alloc_licenses INTEGER NOT NULL DEFAULT 0 CHECK (alloc_licenses >= 0),
                    status TEXT NOT NULL DEFAULT 'running',
                    created_at TEXT NOT NULL,
                    finished_at TEXT
                );
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    at TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    message TEXT NOT NULL,
                    accepted INTEGER NOT NULL,
                    order_json TEXT
                );
                """
            )
            row = conn.execute("SELECT COUNT(*) AS n FROM pool").fetchone()
            if row["n"] == 0:
                conn.execute(
                    "INSERT INTO pool (id, slots, licenses) VALUES (1, ?, ?)",
                    (DEFAULT_CAPACITY.slots, DEFAULT_CAPACITY.licenses),
                )
            self._migrate(conn)

    # ------------------------------------------------------------- migration

    def _migrate(self, conn: sqlite3.Connection) -> None:
        """Bring older databases up to the metering schema.

        A database created before checkout support has no metering tables.
        Per the handover rules such a database starts metering from the
        moment the feature is enabled: every build already holding resources
        gets an open segment starting *now*, so nothing is invented for the
        unobserved past.
        """
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version >= SCHEMA_VERSION:
            return
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS periods (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                opened_at INTEGER NOT NULL,
                opened_at_iso TEXT NOT NULL,
                closed_at INTEGER,
                closed_at_iso TEXT
            );
            CREATE TABLE IF NOT EXISTS bills (
                period_id INTEGER PRIMARY KEY,
                at INTEGER NOT NULL,
                at_iso TEXT NOT NULL,
                bill_json TEXT NOT NULL,
                FOREIGN KEY (period_id) REFERENCES periods (id)
            );
            CREATE TABLE IF NOT EXISTS usage_segments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                period_id INTEGER NOT NULL,
                build_ref INTEGER NOT NULL,
                build_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                slots INTEGER NOT NULL,
                licenses INTEGER NOT NULL,
                started_at INTEGER NOT NULL,
                ended_at INTEGER,
                FOREIGN KEY (period_id) REFERENCES periods (id)
            );
            CREATE INDEX IF NOT EXISTS idx_segments_period
                ON usage_segments (period_id);
            CREATE INDEX IF NOT EXISTS idx_segments_build
                ON usage_segments (build_ref);
            CREATE INDEX IF NOT EXISTS idx_segments_open
                ON usage_segments (ended_at);
            """
        )
        now = int(self._clock())
        if conn.execute("SELECT COUNT(*) AS n FROM meta").fetchone()["n"] == 0:
            max_ref = conn.execute(
                "SELECT COALESCE(MAX(id), 0) AS m FROM builds"
            ).fetchone()["m"]
            conn.execute(
                "INSERT INTO meta (key, value) VALUES ('build_ref_seq', ?)",
                (max_ref,),
            )
            conn.execute(
                "INSERT INTO periods (opened_at, opened_at_iso) VALUES (?, ?)",
                (now, _iso_from_epoch(now)),
            )
            period_id = conn.execute("SELECT last_insert_rowid() AS i").fetchone()["i"]
            # Legacy builds begin metering from enablement, at the holdings
            # they have at this exact moment.
            self._add_build_ref_column(conn)
            for r in conn.execute(
                "SELECT id, name, alloc_slots, alloc_licenses FROM builds "
                "WHERE status = 'running' ORDER BY id"
            ):
                if r["alloc_slots"] > 0 or r["alloc_licenses"] > 0:
                    conn.execute(
                        "INSERT INTO usage_segments (period_id, build_ref, "
                        "build_id, name, slots, licenses, started_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            period_id,
                            r["id"],
                            r["id"],
                            r["name"],
                            r["alloc_slots"],
                            r["alloc_licenses"],
                            now,
                        ),
                    )
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    @staticmethod
    def _add_build_ref_column(conn: sqlite3.Connection) -> None:
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(builds)")}
        if "build_ref" not in cols:
            conn.execute(
                "ALTER TABLE builds ADD COLUMN build_ref INTEGER"
            )
        conn.execute(
            "UPDATE builds SET build_ref = id WHERE build_ref IS NULL"
        )

    # ------------------------------------------------------------------ io

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=15, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 15000")
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        """One serialised write transaction; commits unless an error escapes."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except Exception:
                conn.execute("ROLLBACK")
                raise
            else:
                conn.execute("COMMIT")

    # ------------------------------------------------------------- reading

    @staticmethod
    def _capacity(conn: sqlite3.Connection) -> Capacity:
        row = conn.execute("SELECT slots, licenses FROM pool WHERE id = 1").fetchone()
        return Capacity(slots=row["slots"], licenses=row["licenses"])

    @staticmethod
    def _builds(
        conn: sqlite3.Connection, status: Optional[str] = "running"
    ) -> list[Build]:
        sql = (
            "SELECT id, name, peak_slots, peak_licenses, alloc_slots, alloc_licenses "
            "FROM builds"
        )
        args: tuple = ()
        if status is not None:
            sql += " WHERE status = ?"
            args = (status,)
        sql += " ORDER BY id"
        rows = conn.execute(sql, args).fetchall()
        return [
            Build(
                id=r["id"],
                name=r["name"],
                max_slots=r["peak_slots"],
                max_licenses=r["peak_licenses"],
                alloc_slots=r["alloc_slots"],
                alloc_licenses=r["alloc_licenses"],
            )
            for r in rows
        ]

    @staticmethod
    def _used(conn: sqlite3.Connection) -> tuple[int, int]:
        row = conn.execute(
            "SELECT COALESCE(SUM(alloc_slots), 0) AS s, "
            "COALESCE(SUM(alloc_licenses), 0) AS l "
            "FROM builds WHERE status = 'running'"
        ).fetchone()
        return row["s"], row["l"]

    @staticmethod
    def _history(conn: sqlite3.Connection, limit: int = 14) -> list[dict]:
        rows = conn.execute(
            "SELECT at, kind, message, accepted, order_json FROM events "
            "ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            {
                "at": r["at"],
                "kind": r["kind"],
                "message": r["message"],
                "accepted": bool(r["accepted"]),
                "order": json.loads(r["order_json"]) if r["order_json"] else None,
            }
            for r in rows
        ]

    # ------------------------------------------------------------ metering

    def _tick(self) -> int:
        return int(self._clock())

    def _open_period_id(self, conn: sqlite3.Connection) -> int:
        row = conn.execute(
            "SELECT id FROM periods WHERE closed_at IS NULL ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row is None:  # defensive: migration always opens one
            now = self._tick()
            conn.execute(
                "INSERT INTO periods (opened_at, opened_at_iso) VALUES (?, ?)",
                (now, _iso_from_epoch(now)),
            )
            return conn.execute(
                "SELECT last_insert_rowid() AS i"
            ).fetchone()["i"]
        return row["id"]

    def _next_build_ref(self, conn: sqlite3.Connection) -> int:
        conn.execute(
            "UPDATE meta SET value = value + 1 WHERE key = 'build_ref_seq'"
        )
        return conn.execute(
            "SELECT value FROM meta WHERE key = 'build_ref_seq'"
        ).fetchone()["value"]

    def _close_segments(
        self, conn: sqlite3.Connection, build_ref: int, at: int
    ) -> None:
        """Close the build's open segment (if any) at ``at``."""
        conn.execute(
            "UPDATE usage_segments SET ended_at = ? "
            "WHERE build_ref = ? AND ended_at IS NULL",
            (at, build_ref),
        )

    def _open_segment(
        self,
        conn: sqlite3.Connection,
        build_ref: int,
        build_id: int,
        name: str,
        slots: int,
        licenses: int,
        at: int,
    ) -> None:
        """Open a segment for the holdings in the current open period.

        Zero holdings accrue nothing, so no segment is opened for them; the
        next acquisition opens one at that moment.
        """
        if slots <= 0 and licenses <= 0:
            return
        period_id = self._open_period_id(conn)
        conn.execute(
            "INSERT INTO usage_segments (period_id, build_ref, build_id, "
            "name, slots, licenses, started_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (period_id, build_ref, build_id, name, slots, licenses, at),
        )

    def _reopen_holdings(
        self, conn: sqlite3.Connection, at: int
    ) -> None:
        """Reopen segments for every running build that still holds resources."""
        for r in conn.execute(
            "SELECT build_ref, id, name, alloc_slots, alloc_licenses "
            "FROM builds WHERE status = 'running' "
            "AND (alloc_slots > 0 OR alloc_licenses > 0) ORDER BY id"
        ):
            self._open_segment(
                conn,
                r["build_ref"],
                r["id"],
                r["name"],
                r["alloc_slots"],
                r["alloc_licenses"],
                at,
            )

    def _flush_open_segments(
        self, conn: sqlite3.Connection, at: int
    ) -> None:
        """Close every open segment (period boundary or sample reload)."""
        conn.execute(
            "UPDATE usage_segments SET ended_at = ? WHERE ended_at IS NULL",
            (at,),
        )

    @staticmethod
    def _accrue(
        conn: sqlite3.Connection, period_id: int, at: int
    ) -> list[dict]:
        """Slot-seconds / licence-seconds per build instance for one period.

        Each segment contributes holdings * duration; closed segments use
        their own end time, still-open ones use ``at`` (typically "now").
        Zero-duration segments (e.g. reopened at a checkout boundary that is
        immediately settled) contribute no usage but still count as a build
        instance for generation labelling.  Rows are grouped per build
        instance (``build_ref``), so two same-numbered generations from
        sample reloads stay separate.
        """
        # Every segment-bearing build instance in the period, including ones
        # that only have zero-duration segments, so generation labels remain
        # stable regardless of timing.
        instances = conn.execute(
            """
            SELECT build_ref, build_id, name,
                   MIN(started_at) AS first_at,
                   MAX(COALESCE(ended_at, ?)) AS last_at
            FROM usage_segments
            WHERE period_id = ?
            GROUP BY build_ref
            ORDER BY build_ref
            """,
            (at, period_id),
        ).fetchall()
        usage = {
            r["build_ref"]: (
                int(r["slot_seconds"] or 0),
                int(r["license_seconds"] or 0),
            )
            for r in conn.execute(
                """
                SELECT build_ref,
                       SUM(slots * (COALESCE(ended_at, ?) - started_at))
                           AS slot_seconds,
                       SUM(licenses * (COALESCE(ended_at, ?) - started_at))
                           AS license_seconds
                FROM usage_segments
                WHERE period_id = ?
                  AND COALESCE(ended_at, ?) - started_at > 0
                GROUP BY build_ref
                """,
                (at, at, period_id, at),
            ).fetchall()
        }
        lines = [
            {
                "build_ref": r["build_ref"],
                "build_id": r["build_id"],
                "name": r["name"],
                "slot_seconds": usage.get(r["build_ref"], (0, 0))[0],
                "license_seconds": usage.get(r["build_ref"], (0, 0))[1],
                "first_at": _iso_from_epoch(r["first_at"]),
                "last_at": _iso_from_epoch(r["last_at"]),
            }
            for r in instances
        ]
        # Mark generations that share a build number so the UI can tell
        # same-numbered reload generations apart.
        counts: dict[int, int] = {}
        for line in lines:
            counts[line["build_id"]] = counts.get(line["build_id"], 0) + 1
        seen: dict[int, int] = {}
        for line in lines:
            if counts[line["build_id"]] > 1:
                seen[line["build_id"]] = seen.get(line["build_id"], 0) + 1
                line["generation"] = seen[line["build_id"]]
                line["generation_total"] = counts[line["build_id"]]
            else:
                line["generation"] = None
                line["generation_total"] = 1
        return lines

    def _period_billing(
        self, conn: sqlite3.Connection, at: int
    ) -> dict:
        """Live metering view of the currently open period."""
        period_id = self._open_period_id(conn)
        period = conn.execute(
            "SELECT id, opened_at, opened_at_iso FROM periods WHERE id = ?",
            (period_id,),
        ).fetchone()
        lines = self._accrue(conn, period_id, at)
        return {
            "period_id": period["id"],
            "opened_at": period["opened_at_iso"],
            "opened_epoch": period["opened_at"],
            "lines": lines,
            "total_slot_seconds": sum(x["slot_seconds"] for x in lines),
            "total_license_seconds": sum(x["license_seconds"] for x in lines),
        }

    def _bills(self, conn: sqlite3.Connection, limit: int = 20) -> list[dict]:
        rows = conn.execute(
            "SELECT bill_json FROM bills ORDER BY period_id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [json.loads(r["bill_json"]) for r in rows]

    def snapshot(self) -> dict:
        with self._connect() as conn:
            capacity = self._capacity(conn)
            active = self._builds(conn)
            rows = conn.execute(
                "SELECT id, name, peak_slots, peak_licenses, alloc_slots, "
                "alloc_licenses, status FROM builds ORDER BY id"
            ).fetchall()
            order = find_completion_order(capacity, active)
            used_slots, used_licenses = self._used(conn)
            history = self._history(conn)
            billing = self._period_billing(conn, self._tick())
            bills = self._bills(conn)
        return {
            "capacity": {"slots": capacity.slots, "licenses": capacity.licenses},
            "used": {"slots": used_slots, "licenses": used_licenses},
            "free": {
                "slots": capacity.slots - used_slots,
                "licenses": capacity.licenses - used_licenses,
            },
            "builds": [
                {
                    "id": r["id"],
                    "name": r["name"],
                    "peak_slots": r["peak_slots"],
                    "peak_licenses": r["peak_licenses"],
                    "alloc_slots": r["alloc_slots"],
                    "alloc_licenses": r["alloc_licenses"],
                    "need_slots": r["peak_slots"] - r["alloc_slots"],
                    "need_licenses": r["peak_licenses"] - r["alloc_licenses"],
                    "status": r["status"],
                }
                for r in rows
            ],
            "order": order,
            "safe": order is not None,
            "history": history,
            "billing": billing,
            "bills": bills,
        }

    # ------------------------------------------------------------ helpers

    @staticmethod
    def _record(
        conn: sqlite3.Connection,
        kind: str,
        message: str,
        accepted: bool,
        order: Optional[list[dict]],
    ) -> None:
        conn.execute(
            "INSERT INTO events (at, kind, message, accepted, order_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                _now(),
                kind,
                message,
                1 if accepted else 0,
                json.dumps(order, ensure_ascii=False) if order else None,
            ),
        )

    def _audit_rejection(self, kind: str, action: str, message: str) -> None:
        """Append a refused-attempt audit row, touching no pool state.

        A rejected request must still be visible to whoever audits the pool,
        but it must not move capacity or allocations by even one unit.
        """
        try:
            with self._transaction() as conn:
                self._record(conn, kind, f"{action}被拒绝：{message}", False, None)
        except sqlite3.Error:
            # Auditing must never mask the original rejection.
            pass

    @staticmethod
    def _check_peaks(peak_slots: int, peak_licenses: int) -> None:
        if peak_slots < 0 or peak_licenses < 0:
            raise PoolError("峰值不能为负数")
        if peak_slots + peak_licenses == 0:
            raise PoolError("峰值不能同时为 0")

    @staticmethod
    def _unsafe_error(capacity: Capacity, builds: list[Build]) -> PoolError:
        info = diagnose_unsafe(capacity, builds)
        stuck = "、".join(b["name"] for b in info["blocked"]) or "现有构建"
        return PoolError(
            f"无法为所有构建排出一条依次领足峰值、完工并归还资源的顺序"
            f"（卡住：{stuck}；空闲 {info['free_slots']} 槽 / "
            f"{info['free_licenses']} 许可证）。容量和占用保持不变。",
            {"diagnosis": info},
        )

    def _guard(self, *, kind: str, action: str | Callable[[], str]):
        """Run one write transaction, rolling back and auditing rejections.

        ``action`` may be a callable so a handler can refine the label once it
        has looked up the build (e.g. use its real name rather than its id).
        A :class:`PoolError` aborts the transaction, so neither capacity nor
        allocations change.  The rejection is then appended through a fresh
        short transaction purely as an audit trail.
        """
        store = self

        @contextmanager
        def scope():
            try:
                with store._transaction() as conn:
                    yield conn
            except PoolError as exc:
                label = action() if callable(action) else action
                store._audit_rejection(kind, label, exc.message)
                raise

        return scope()

    @staticmethod
    def _prefixed(action: str, exc: PoolError) -> PoolError:
        return PoolError(f"{action}被拒绝：{exc.message}", exc.detail)

    @staticmethod
    def _label(current: str | Callable[[], str]) -> str:
        return current() if callable(current) else current

    # ------------------------------------------------------------ mutation

    def start_build(self, name: str, peak_slots: int, peak_licenses: int) -> dict:
        name = (name or "").strip()
        label = f"启动构建 {name or '(未命名)'}"
        try:
            if not name:
                raise PoolError("构建名称不能为空")
            if len(name) > 80:
                raise PoolError("构建名称最长 80 个字符")
            self._check_peaks(peak_slots, peak_licenses)
            with self._guard(kind="start", action=label) as conn:
                capacity = self._capacity(conn)
                active = self._builds(conn)
                placeholder_id = max((b.id for b in active), default=0) + 1
                prospective = active + [
                    Build(
                        id=placeholder_id,
                        name=name,
                        max_slots=peak_slots,
                        max_licenses=peak_licenses,
                    )
                ]
                if find_completion_order(capacity, prospective) is None:
                    raise self._unsafe_error(capacity, prospective)
                build_ref = self._next_build_ref(conn)
                conn.execute(
                    "INSERT INTO builds (build_ref, name, peak_slots, "
                    "peak_licenses, alloc_slots, alloc_licenses, status, "
                    "created_at) VALUES (?, ?, ?, ?, 0, 0, 'running', ?)",
                    (build_ref, name, peak_slots, peak_licenses, _now()),
                )
                self._record(
                    conn,
                    "start",
                    f"启动构建 {name}（峰值 {peak_slots} 槽 / "
                    f"{peak_licenses} 许可证）",
                    True,
                    find_completion_order(capacity, self._builds(conn)),
                )
        except PoolError as exc:
            raise self._prefixed(label, exc) from exc
        return self.snapshot()

    def acquire(self, build_id: int, slots: int, licenses: int) -> dict:
        state = {"label": f"构建 #{build_id} 分次领取"}
        try:
            if slots < 0 or licenses < 0:
                raise PoolError("领取量不能为负数")
            if slots == 0 and licenses == 0:
                raise PoolError("本次领取量不能同时为 0")
            with self._guard(
                kind="acquire", action=lambda: state["label"]
            ) as conn:
                row = conn.execute(
                    "SELECT * FROM builds WHERE id = ?", (build_id,)
                ).fetchone()
                if row is None:
                    raise PoolError("构建不存在")
                if row["status"] != "running":
                    raise PoolError("构建已完工，不能继续领取")
                state["label"] = f"构建 {row['name']} 分次领取"
                new_slots = row["alloc_slots"] + slots
                new_licenses = row["alloc_licenses"] + licenses
                if new_slots > row["peak_slots"] or new_licenses > row["peak_licenses"]:
                    raise PoolError(
                        f"{row['name']} 峰值 {row['peak_slots']} 槽 / "
                        f"{row['peak_licenses']} 许可证，已占 {row['alloc_slots']} / "
                        f"{row['alloc_licenses']}，本次最多还能领 "
                        f"{row['peak_slots'] - row['alloc_slots']} / "
                        f"{row['peak_licenses'] - row['alloc_licenses']}"
                    )
                capacity = self._capacity(conn)
                used_slots, used_licenses = self._used(conn)
                if (
                    used_slots + slots > capacity.slots
                    or used_licenses + licenses > capacity.licenses
                ):
                    raise PoolError(
                        f"当前空闲不足：需要 {slots} 槽 / {licenses} 许可证，"
                        f"只剩 {capacity.slots - used_slots} / "
                        f"{capacity.licenses - used_licenses}"
                    )
                active = self._builds(conn)
                prospective = [
                    replace(b, alloc_slots=new_slots, alloc_licenses=new_licenses)
                    if b.id == build_id
                    else b
                    for b in active
                ]
                if find_completion_order(capacity, prospective) is None:
                    raise self._unsafe_error(capacity, prospective)
                at = self._tick()
                conn.execute(
                    "UPDATE builds SET alloc_slots = ?, alloc_licenses = ? "
                    "WHERE id = ?",
                    (new_slots, new_licenses, build_id),
                )
                # Metering follows the effective order: the old holdings stop
                # accruing at this instant and the new holdings start here.
                self._close_segments(conn, row["build_ref"], at)
                self._open_segment(
                    conn,
                    row["build_ref"],
                    build_id,
                    row["name"],
                    new_slots,
                    new_licenses,
                    at,
                )
                self._record(
                    conn,
                    "acquire",
                    f"{row['name']} 领取 {slots} 槽 / {licenses} 许可证",
                    True,
                    find_completion_order(capacity, self._builds(conn)),
                )
        except PoolError as exc:
            raise self._prefixed(self._label(state["label"]), exc) from exc
        return self.snapshot()

    def shrink(self, slots: int, licenses: int) -> dict:
        label = "缩容"
        message = f"缩容到 {slots} 槽 / {licenses} 许可证"
        try:
            if slots < 0 or licenses < 0:
                raise PoolError("容量不能为负数")
            with self._guard(kind="shrink", action=label) as conn:
                capacity = self._capacity(conn)
                used_slots, used_licenses = self._used(conn)
                if slots < used_slots or licenses < used_licenses:
                    raise PoolError(
                        f"缩容不能低于当前占用：占用 {used_slots} 槽 / "
                        f"{used_licenses} 许可证，目标 {slots} / {licenses}"
                    )
                if slots > capacity.slots or licenses > capacity.licenses:
                    raise PoolError("缩容目标不能大于当前容量")
                active = self._builds(conn)
                prospective_capacity = Capacity(slots=slots, licenses=licenses)
                if find_completion_order(prospective_capacity, active) is None:
                    raise self._unsafe_error(prospective_capacity, active)
                conn.execute(
                    "UPDATE pool SET slots = ?, licenses = ? WHERE id = 1",
                    (slots, licenses),
                )
                self._record(
                    conn,
                    "shrink",
                    message,
                    True,
                    find_completion_order(
                        prospective_capacity, self._builds(conn)
                    ),
                )
        except PoolError as exc:
            raise self._prefixed(label, exc) from exc
        return self.snapshot()

    def finish(self, build_id: int) -> dict:
        label = f"构建 #{build_id} 完工"
        try:
            with self._guard(kind="finish", action=label) as conn:
                row = conn.execute(
                    "SELECT * FROM builds WHERE id = ?", (build_id,)
                ).fetchone()
                if row is None:
                    raise PoolError("构建不存在")
                if row["status"] != "running":
                    raise PoolError("构建已经完工")
                at = self._tick()
                # The return takes effect now: no segment may stay open past
                # the finish, so the build stops accruing at this instant.
                self._close_segments(conn, row["build_ref"], at)
                conn.execute(
                    "UPDATE builds SET alloc_slots = 0, alloc_licenses = 0, "
                    "status = 'finished', finished_at = ? WHERE id = ?",
                    (_now(), build_id),
                )
                self._record(
                    conn,
                    "finish",
                    f"{row['name']} 完工，归还 {row['alloc_slots']} 槽 / "
                    f"{row['alloc_licenses']} 许可证",
                    True,
                    find_completion_order(
                        self._capacity(conn), self._builds(conn)
                    ),
                )
        except PoolError as exc:
            raise self._prefixed(label, exc) from exc
        return self.snapshot()


    # ---------------------------------------------------------------- demo

    def seed_if_empty(self) -> bool:
        """Seed the canned demo only when the pool has never been touched.

        The check and the write happen under one ``BEGIN IMMEDIATE`` lock, so
        two gunicorn workers starting together cannot both seed (which would
        duplicate the sample builds).
        """
        with self._transaction() as conn:
            touched = conn.execute(
                "SELECT (SELECT COUNT(*) FROM builds) + "
                "(SELECT COUNT(*) FROM events) AS n"
            ).fetchone()["n"]
            if touched:
                return False
            self._write_sample(conn)
        return True

    def seed_sample(self) -> dict:
        """Reset to the canned demo: safe state, three running builds."""
        with self._transaction() as conn:
            self._write_sample(conn)
        return self.snapshot()

    def _write_sample(self, conn: sqlite3.Connection) -> None:
        at = self._tick()
        # Reload settles the previous world: every open segment is closed as
        # a return, so old builds stop accruing at this instant.  The segments
        # themselves are kept (never deleted) so prior bills stay intact.
        self._flush_open_segments(conn, at)
        conn.execute("DELETE FROM builds")
        conn.execute("DELETE FROM events")
        # Restart build ids at 1 so the demo page is reproducible.  The
        # global build_ref sequence is NOT reset, which keeps same-numbered
        # reload generations distinguishable in the bills.
        conn.execute(
            "DELETE FROM sqlite_sequence WHERE name IN ('builds', 'events')"
        )
        conn.execute(
            "UPDATE pool SET slots = ?, licenses = ? WHERE id = 1",
            (DEFAULT_CAPACITY.slots, DEFAULT_CAPACITY.licenses),
        )
        for name, ps, pl, ass, asl in SAMPLE_BUILDS:
            build_ref = self._next_build_ref(conn)
            conn.execute(
                "INSERT INTO builds (build_ref, name, peak_slots, "
                "peak_licenses, alloc_slots, alloc_licenses, status, "
                "created_at) VALUES (?, ?, ?, ?, ?, ?, 'running', ?)",
                (build_ref, name, ps, pl, ass, asl, _now()),
            )
            new_id = conn.execute(
                "SELECT last_insert_rowid() AS i"
            ).fetchone()["i"]
            # New sample holdings start metering from this very instant.
            self._open_segment(
                conn, build_ref, new_id, name, ass, asl, at
            )
        order = find_completion_order(self._capacity(conn), self._builds(conn))
        if order is None:
            raise RuntimeError("sample data must be safe")
        self._record(
            conn,
            "seed",
            "载入样例：3 个在跑构建，容量 8 槽 / 6 许可证",
            True,
            order,
        )

    # ------------------------------------------------------------- checkout

    def checkout(self) -> dict:
        """Close the current billing period and return its bill.

        Running builds keep running: their open segments are closed at the
        checkout instant and immediately reopened in a fresh period, so the
        holdings before and after checkout are billed to two different
        periods.  Repeating a checkout while the current period has accrued
        nothing returns the previous bill verbatim (also after a restart,
        because bills are persisted).  Any failure rolls the whole
        transaction back and the current period simply keeps accumulating;
        the fault is then surfaced as a :class:`PoolError` so the caller can
        report it without leaving the billing timeline half-moved.
        """
        try:
            with self._transaction() as conn:
                at = self._tick()
                open_id = self._open_period_id(conn)
                # "Nothing metered" means no segment with positive duration:
                # the zero-duration segments reopened at a checkout boundary
                # do not count, so an immediate repeat hands back the prior
                # bill.
                metered = conn.execute(
                    "SELECT COUNT(*) AS n FROM usage_segments "
                    "WHERE period_id = ? "
                    "AND COALESCE(ended_at, ?) - started_at > 0",
                    (open_id, at),
                ).fetchone()["n"]
                previous = conn.execute(
                    "SELECT bill_json FROM bills "
                    "ORDER BY period_id DESC LIMIT 1"
                ).fetchone()
                # Idempotent repeat: the period has metered nothing at all, so
                # a previous bill exists and is handed back unchanged.
                if metered == 0 and previous is not None:
                    bill = json.loads(previous["bill_json"])
                    self._record(
                        conn,
                        "checkout",
                        f"重复结账：本期尚无用量，原样返回第 "
                        f"{bill['period_id']} 期账单",
                        True,
                        None,
                    )
                    return {
                        "bill": bill,
                        "repeated": True,
                        "state": None,
                    }

                lines = self._accrue(conn, open_id, at)
                period = conn.execute(
                    "SELECT opened_at, opened_at_iso FROM periods "
                    "WHERE id = ?",
                    (open_id,),
                ).fetchone()
                bill = {
                    "period_id": open_id,
                    "opened_at": period["opened_at_iso"],
                    "opened_epoch": period["opened_at"],
                    "closed_at": _iso_from_epoch(at),
                    "closed_epoch": at,
                    "lines": lines,
                    "total_slot_seconds": sum(
                        x["slot_seconds"] for x in lines
                    ),
                    "total_license_seconds": sum(
                        x["license_seconds"] for x in lines
                    ),
                }
                # Period boundary: close every open segment (pre-checkout
                # usage belongs to the old period), then reopen current
                # holdings in the new period so running builds continue
                # without interruption.
                self._flush_open_segments(conn, at)
                conn.execute(
                    "UPDATE periods SET closed_at = ?, closed_at_iso = ? "
                    "WHERE id = ?",
                    (at, _iso_from_epoch(at), open_id),
                )
                conn.execute(
                    "INSERT INTO periods (opened_at, opened_at_iso) "
                    "VALUES (?, ?)",
                    (at, _iso_from_epoch(at)),
                )
                new_period_id = conn.execute(
                    "SELECT last_insert_rowid() AS i"
                ).fetchone()["i"]
                assert new_period_id == open_id + 1
                self._reopen_holdings(conn, at)
                conn.execute(
                    "INSERT INTO bills (period_id, at, at_iso, bill_json) "
                    "VALUES (?, ?, ?, ?)",
                    (
                        open_id,
                        at,
                        _iso_from_epoch(at),
                        json.dumps(bill, ensure_ascii=False),
                    ),
                )
                self._record(
                    conn,
                    "checkout",
                    f"交班结账：第 {open_id} 期出账，共 "
                    f"{bill['total_slot_seconds']} 槽秒 / "
                    f"{bill['total_license_seconds']} 许可证秒",
                    True,
                    None,
                )
        except sqlite3.Error as exc:
            # The transaction has already rolled back: periods, segments and
            # bills are untouched, so the current period simply keeps
            # accumulating.  Audit the failure through a fresh short
            # transaction and surface a normal business error to the caller.
            self._audit_rejection(
                "checkout", "交班结账", f"结账失败，本期继续累计（{exc}）"
            )
            raise PoolError(
                f"交班结账失败：{exc}；账期与用量保持不变，本期继续累计。"
            ) from exc
        return {"bill": bill, "repeated": False, "state": self.snapshot()}

    def get_bill(self, period_id: int) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT bill_json FROM bills WHERE period_id = ?",
                (period_id,),
            ).fetchone()
        return json.loads(row["bill_json"]) if row else None
