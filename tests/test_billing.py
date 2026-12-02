"""Shift-checkout metering tests: slot-seconds / licence-seconds billing.

A fake clock makes every duration deterministic.  Metering rule under test:
a build accrues holdings * whole-seconds-held, segments are cut at the
instant each action becomes effective, and checkout splits the timeline of
running builds into two periods without stopping them.
"""

from __future__ import annotations

import sqlite3

import pytest

from build_pool.app import create_app
from build_pool.store import PoolError, SCHEMA_VERSION, Store


class FakeClock:
    def __init__(self, start: int = 1_000_000):
        self.t = start

    def __call__(self) -> float:
        return float(self.t)

    def advance(self, seconds: int) -> None:
        self.t += seconds


@pytest.fixture()
def clock():
    return FakeClock()


@pytest.fixture()
def store(tmp_path, clock):
    return Store(tmp_path / "pool.sqlite3", clock=clock)


def names(state):
    return {b["name"]: b for b in state["builds"]}


def line_for(billing, build_id, generation=None):
    matches = [
        x
        for x in billing["lines"]
        if x["build_id"] == build_id
        and (generation is None or x["generation"] == generation)
    ]
    assert matches, f"no bill line for build {build_id}"
    return matches[0]


def test_seed_starts_metering_at_enablement_with_no_invented_past(store, clock):
    state = store.seed_sample()
    billing = state["billing"]
    assert billing["period_id"] == 1
    assert billing["total_slot_seconds"] == 0
    assert billing["total_license_seconds"] == 0
    # The three sample builds hold 4/4 in total and each holding build has an
    # open segment starting exactly at enablement.
    with store._connect() as conn:
        open_segments = conn.execute(
            "SELECT build_id, slots, licenses, started_at, ended_at "
            "FROM usage_segments ORDER BY build_id"
        ).fetchall()
    assert [r["build_id"] for r in open_segments] == [1, 2, 3]
    assert [(r["slots"], r["licenses"]) for r in open_segments] == [
        (2, 1),
        (1, 2),
        (1, 1),
    ]
    assert all(r["ended_at"] is None for r in open_segments)
    assert all(r["started_at"] == clock.t for r in open_segments)


def test_holdings_times_duration_accrues_per_build(store, clock):
    state = store.seed_sample()
    dsp = names(state)["fpga-dsp-core"]  # holds 2 slots / 1 licence
    video = names(state)["fpga-video-pipe"]  # holds 1 slot / 2 licences
    clock.advance(10)
    billing = store.snapshot()["billing"]
    dsp_line = line_for(billing, dsp["id"])
    video_line = line_for(billing, video["id"])
    assert dsp_line["slot_seconds"] == 2 * 10
    assert dsp_line["license_seconds"] == 1 * 10
    assert video_line["slot_seconds"] == 1 * 10
    assert video_line["license_seconds"] == 2 * 10
    assert billing["total_slot_seconds"] == 4 * 10
    assert billing["total_license_seconds"] == 4 * 10


def test_acquire_cuts_segment_at_effective_instant(store, clock):
    state = store.seed_sample()
    dsp = names(state)["fpga-dsp-core"]
    clock.advance(5)  # 2/1 held for 5s
    store.acquire(dsp["id"], 1, 1)  # now 3/2
    clock.advance(4)  # 3/2 held for 4s
    billing = store.snapshot()["billing"]
    line = line_for(billing, dsp["id"])
    assert line["slot_seconds"] == 2 * 5 + 3 * 4
    assert line["license_seconds"] == 1 * 5 + 2 * 4


def test_finish_stops_metering_at_return_instant(store, clock):
    state = store.seed_sample()
    dsp = names(state)["fpga-dsp-core"]
    clock.advance(6)
    store.finish(dsp["id"])
    clock.advance(9)  # finished: must accrue nothing further
    billing = store.snapshot()["billing"]
    line = line_for(billing, dsp["id"])
    assert line["slot_seconds"] == 2 * 6
    assert line["license_seconds"] == 1 * 6
    assert line["last_at"] != billing["opened_at"]


def test_interleaved_actions_post_in_effective_order(store, clock):
    state = store.seed_sample()
    dsp = names(state)["fpga-dsp-core"]
    video = names(state)["fpga-video-pipe"]
    clock.advance(3)
    store.acquire(dsp["id"], 1, 0)  # dsp 3/1
    clock.advance(2)
    store.acquire(video["id"], 0, 1)  # video 1/3
    clock.advance(4)
    store.finish(dsp["id"])  # dsp returns at t+9
    clock.advance(1)
    billing = store.snapshot()["billing"]
    dsp_line = line_for(billing, dsp["id"])
    video_line = line_for(billing, video["id"])
    # dsp: 2 slots for 3s, then 3 slots for 6s; licences 1 for 9s
    assert dsp_line["slot_seconds"] == 2 * 3 + 3 * 6
    assert dsp_line["license_seconds"] == 1 * 9
    # video: 1/2 for 5s, then 1/3 for 5s (still running)
    assert video_line["slot_seconds"] == 1 * 10
    assert video_line["license_seconds"] == 2 * 5 + 3 * 5


def test_checkout_splits_running_build_into_two_periods(store, clock):
    state = store.seed_sample()
    dsp = names(state)["fpga-dsp-core"]  # 2/1, keeps running
    clock.advance(8)
    result = store.checkout()
    assert result["repeated"] is False
    bill1 = result["bill"]
    assert bill1["period_id"] == 1
    line = next(x for x in bill1["lines"] if x["build_id"] == dsp["id"])
    assert line["slot_seconds"] == 2 * 8
    assert line["license_seconds"] == 1 * 8

    # The build is still running with unchanged holdings.
    after = store.snapshot()
    still = names(after)["fpga-dsp-core"]
    assert still["status"] == "running"
    assert (still["alloc_slots"], still["alloc_licenses"]) == (2, 1)
    # New period starts clean at zero.
    assert after["billing"]["period_id"] == 2
    assert after["billing"]["total_slot_seconds"] == 0

    clock.advance(5)
    billing2 = store.snapshot()["billing"]
    line2 = line_for(billing2, dsp["id"])
    assert line2["slot_seconds"] == 2 * 5
    assert line2["license_seconds"] == 1 * 5

    result2 = store.checkout()
    bill2 = result2["bill"]
    assert bill2["period_id"] == 2
    line_p2 = next(x for x in bill2["lines"] if x["build_id"] == dsp["id"])
    assert line_p2["slot_seconds"] == 2 * 5
    assert line_p2["license_seconds"] == 1 * 5


def test_repeat_checkout_without_usage_returns_same_bill(store, clock):
    store.seed_sample()
    clock.advance(4)
    first = store.checkout()["bill"]
    second = store.checkout()
    assert second["repeated"] is True
    assert second["bill"] == first
    third = store.checkout()
    assert third["bill"] == first
    # No extra period was opened.
    assert store.snapshot()["billing"]["period_id"] == 2


def test_repeat_checkout_after_new_usage_bills_new_period(store, clock):
    state = store.seed_sample()
    dsp = names(state)["fpga-dsp-core"]
    clock.advance(3)
    bill1 = store.checkout()["bill"]
    assert store.checkout()["bill"] == bill1  # empty repeat
    clock.advance(7)
    result = store.checkout()
    assert result["repeated"] is False
    bill2 = result["bill"]
    assert bill2["period_id"] == bill1["period_id"] + 1
    line = next(x for x in bill2["lines"] if x["build_id"] == dsp["id"])
    assert line["slot_seconds"] == 2 * 7


def test_bills_survive_reopen(tmp_path, clock):
    db = tmp_path / "persist.sqlite3"
    store = Store(db, clock=clock)
    state = store.seed_sample()
    dsp = names(state)["fpga-dsp-core"]
    clock.advance(6)
    bill = store.checkout()["bill"]
    # Reopen with a brand-new Store (simulates process restart).
    reopened = Store(db, clock=clock)
    assert reopened.get_bill(bill["period_id"]) == bill
    repeat = reopened.checkout()
    assert repeat["repeated"] is True
    assert repeat["bill"] == bill
    line = next(x for x in repeat["bill"]["lines"] if x["build_id"] == dsp["id"])
    assert line["slot_seconds"] == 2 * 6


def test_reload_closes_old_builds_and_new_generation_starts_now(store, clock):
    state = store.seed_sample()
    dsp = names(state)["fpga-dsp-core"]
    clock.advance(10)
    reload_at = clock.t
    state = store.seed_sample()  # reload sample
    # Old generation settled at reload instant: 2/1 for 10s.
    billing = state["billing"]
    old_line = line_for(billing, dsp["id"], generation=1)
    assert old_line["slot_seconds"] == 2 * 10
    assert old_line["license_seconds"] == 1 * 10
    # New generation has zero accrued usage and starts at reload time.
    clock.advance(3)
    billing = store.snapshot()["billing"]
    lines = [x for x in billing["lines"] if x["build_id"] == dsp["id"]]
    assert len(lines) == 2
    assert lines[0]["generation"] == 1 and lines[1]["generation"] == 2
    assert lines[1]["slot_seconds"] == 2 * 3
    assert lines[1]["first_at"] == lines[0]["last_at"]
    assert lines[1]["first_at"] != ""
    # Both generations survive checkout as separate lines.
    bill = store.checkout()["bill"]
    bill_lines = [x for x in bill["lines"] if x["build_id"] == dsp["id"]]
    assert [x["generation"] for x in bill_lines] == [1, 2]
    assert bill_lines[0]["slot_seconds"] == 2 * 10
    assert bill_lines[1]["slot_seconds"] == 2 * 3
    assert reload_at  # reload happened at a known instant


def test_reload_then_checkout_old_bill_keeps_old_generation(store, clock):
    store.seed_sample()
    clock.advance(5)
    store.checkout()  # period 1 bill holds generation #1
    clock.advance(2)
    store.seed_sample()  # reload inside period 2
    clock.advance(4)
    bill2 = store.checkout()["bill"]
    # Period 2 only contains the reload boundary onward; the period-1 bill
    # is untouched and still lists the first generation.
    bill1 = store.get_bill(1)
    assert bill1 is not None
    assert {x["build_ref"] for x in bill1["lines"]} != {
        x["build_ref"] for x in bill2["lines"]
    }


def test_checkout_failure_keeps_period_accumulating(tmp_path, clock, monkeypatch):
    db = tmp_path / "fail.sqlite3"
    store = Store(db, clock=clock)
    state = store.seed_sample()
    dsp = names(state)["fpga-dsp-core"]
    clock.advance(4)
    bills_before = len(store.snapshot()["bills"])

    real_flush = Store._flush_open_segments

    def boom(self, conn, at):
        raise sqlite3.Error("simulated disk fault")

    monkeypatch.setattr(Store, "_flush_open_segments", boom)
    # The transaction wrapper rolls the fault back; checkout surfaces a
    # PoolError without persisting a period boundary or a bill.
    with pytest.raises(PoolError):
        store.checkout()
    monkeypatch.setattr(Store, "_flush_open_segments", real_flush)

    # Transaction rolled back: still period 1, no new bill, usage intact.
    snapshot = store.snapshot()
    assert snapshot["billing"]["period_id"] == 1
    assert len(snapshot["bills"]) == bills_before
    assert snapshot["history"][0]["accepted"] is False
    assert "结账失败" in snapshot["history"][0]["message"]
    clock.advance(2)
    billing = store.snapshot()["billing"]
    line = line_for(billing, dsp["id"])
    assert line["slot_seconds"] == 2 * 6
    assert line["license_seconds"] == 1 * 6
    # A later checkout succeeds and bills the whole unbroken period.
    bill = store.checkout()["bill"]
    line = next(x for x in bill["lines"] if x["build_id"] == dsp["id"])
    assert line["slot_seconds"] == 2 * 6
    assert store.get_bill(1) == bill


def test_legacy_database_meters_from_enablement(tmp_path, clock):
    """A pre-checkout database starts metering when the feature opens."""
    db = tmp_path / "legacy.sqlite3"
    # Build the old-schema database directly, without metering tables.
    legacy = sqlite3.connect(db)
    legacy.executescript(
        """
        CREATE TABLE pool (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            slots INTEGER NOT NULL,
            licenses INTEGER NOT NULL
        );
        CREATE TABLE builds (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            peak_slots INTEGER NOT NULL,
            peak_licenses INTEGER NOT NULL,
            alloc_slots INTEGER NOT NULL DEFAULT 0,
            alloc_licenses INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'running',
            created_at TEXT NOT NULL,
            finished_at TEXT
        );
        CREATE TABLE events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            at TEXT NOT NULL, kind TEXT NOT NULL, message TEXT NOT NULL,
            accepted INTEGER NOT NULL, order_json TEXT
        );
        INSERT INTO pool (id, slots, licenses) VALUES (1, 8, 6);
        INSERT INTO builds (name, peak_slots, peak_licenses, alloc_slots,
            alloc_licenses, status, created_at)
            VALUES ('old-job', 4, 3, 3, 2, 'running', '2026-01-01T00:00:00+00:00');
        """
    )
    legacy.commit()
    legacy.close()

    enabled_at = clock.t
    store = Store(db, clock=clock)  # migration runs on open
    with store._connect() as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        seg = conn.execute(
            "SELECT * FROM usage_segments WHERE build_id = 1"
        ).fetchone()
    assert seg["slots"] == 3 and seg["licenses"] == 2
    assert seg["started_at"] == enabled_at  # nothing invented for the past
    assert seg["ended_at"] is None

    clock.advance(5)
    billing = store.snapshot()["billing"]
    line = line_for(billing, 1)
    assert line["slot_seconds"] == 3 * 5
    assert line["license_seconds"] == 2 * 5


def test_zero_holding_build_accrues_nothing_until_first_acquire(store, clock):
    store.seed_sample()
    state = store.start_build("fresh", 2, 2)  # starts at 0/0
    fresh = names(state)["fresh"]
    clock.advance(4)
    billing = store.snapshot()["billing"]
    assert all(x["build_id"] != fresh["id"] for x in billing["lines"])
    store.acquire(fresh["id"], 2, 1)
    clock.advance(3)
    billing = store.snapshot()["billing"]
    line = line_for(billing, fresh["id"])
    assert line["slot_seconds"] == 2 * 3
    assert line["license_seconds"] == 1 * 3


# -------------------------------------------------------------------- HTTP


@pytest.fixture()
def client(tmp_path, clock):
    app = create_app(
        {
            "DATABASE": str(tmp_path / "http.sqlite3"),
            "TESTING": True,
        }
    )
    # The store was built with the wall clock; swap in the fake clock and
    # normalise its baseline so every metred duration is deterministic.
    store = app.extensions["pool_store"]
    store._clock = clock
    with store._connect() as conn:
        # Re-base the migration-created period/segments onto the fake clock.
        conn.execute(
            "UPDATE periods SET opened_at = ?, opened_at_iso = ?",
            (clock.t, _iso(clock.t)),
        )
        conn.execute(
            "UPDATE usage_segments SET started_at = ? WHERE ended_at IS NULL",
            (clock.t,),
        )
    return app.test_client()


def _iso(epoch: int) -> str:
    from datetime import datetime, timezone

    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat(
        timespec="seconds"
    )


def test_checkout_http_and_bill_endpoint(client, clock):
    state = client.get("/api/state").get_json()["state"]
    bid = state["builds"][0]["id"]
    clock.advance(3)
    resp = client.post("/api/checkout", json={})
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["ok"] is True
    assert body["repeated"] is False
    bill = body["bill"]
    line = next(x for x in bill["lines"] if x["build_id"] == bid)
    # Sample build #1 holds 2 slots / 1 licence for 3 advanced seconds.
    assert line["slot_seconds"] == 2 * 3
    assert line["license_seconds"] == 1 * 3
    fetched = client.get(f"/api/bills/{bill['period_id']}")
    assert fetched.status_code == 200
    assert fetched.get_json()["bill"] == bill
    missing = client.get("/api/bills/999")
    assert missing.status_code == 404


def test_repeat_checkout_http_returns_original(client, clock):
    clock.advance(2)
    first = client.post("/api/checkout", json={}).get_json()
    again = client.post("/api/checkout", json={}).get_json()
    assert again["repeated"] is True
    assert again["bill"] == first["bill"]


def test_concurrent_checkouts_serialise_to_distinct_bills(tmp_path, clock):
    import threading

    db = str(tmp_path / "race.sqlite3")
    app_a = create_app({"DATABASE": db, "TESTING": True})
    app_b = create_app({"DATABASE": db, "TESTING": True})
    for app in (app_a, app_b):
        store = app.extensions["pool_store"]
        store._clock = clock
        with store._connect() as conn:
            conn.execute(
                "UPDATE periods SET opened_at = ?, opened_at_iso = ?",
                (clock.t, _iso(clock.t)),
            )
            conn.execute(
                "UPDATE usage_segments SET started_at = ? "
                "WHERE ended_at IS NULL",
                (clock.t,),
            )
    clock.advance(5)  # give period 1 real metered usage before the race
    results = []

    def hit(app):
        with app.test_client() as c:
            r = c.post("/api/checkout", json={})
            results.append((r.status_code, r.get_json()))

    threads = [threading.Thread(target=hit, args=(app_a,)),
               threading.Thread(target=hit, args=(app_b,))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert all(status == 200 for status, _ in results)
    # Serialised by BEGIN IMMEDIATE: one real bill, one repeated return.
    assert sorted(body["repeated"] for _, body in results) == [False, True]
    assert results[0][1]["bill"] == results[1][1]["bill"]
