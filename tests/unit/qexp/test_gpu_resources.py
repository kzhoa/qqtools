"""Unit tests for pure runtime/gpu_resources.py helpers."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from qqtools.plugins.qexp.runtime.gpu_resources import (
    DEFAULT_EXTERNAL_VRAM_POLICY,
    GATHER_ARMING_ACCEPTED_VRAM_STATUSES,
    evaluate_gpu_capacity_known,
    evaluate_policy_gpu_capacity,
    evaluate_structural_gpu_capacity_snapshot,
    extract_external_vram_mapping,
    order_free_gpus_by_external_vram,
    summarize_external_vram_evidence,
    validate_machine_reservations_readonly,
)


def test_evaluate_gpu_capacity_known_fail_closed_precedence() -> None:
    assert evaluate_gpu_capacity_known({"visible_status": "available", "discovery_status": "ok"}) == (True, None)
    assert evaluate_gpu_capacity_known({"visible_status": "empty", "discovery_status": "available"}) == (True, None)
    assert evaluate_gpu_capacity_known({"capacity_known": False, "visible_status": "available"})[0] is False
    assert evaluate_gpu_capacity_known({"visible_status": "pending"})[0] is False
    assert evaluate_gpu_capacity_known({"visible_status": "empty", "discovery_status": "unavailable"})[0] is False
    # Conflicting top-level pending vs nested available MUST fail closed.
    assert (
        evaluate_gpu_capacity_known(
            {"visible_status": "pending", "gpu_policy": {"visible_status": "available", "visible_gpu_ids": [0, 1]}}
        )[0]
        is False
    )
    # Conflicting top-level available vs nested pending MUST also fail closed.
    assert (
        evaluate_gpu_capacity_known(
            {"visible_status": "available", "gpu_policy": {"visible_status": "pending", "visible_gpu_ids": [0, 1]}}
        )[0]
        is False
    )
    assert evaluate_gpu_capacity_known({}, require_visible_status=True)[0] is False
    assert evaluate_gpu_capacity_known({}, require_visible_status=False) == (True, None)


def test_external_vram_summarization_representations_and_fresh_status() -> None:
    # List-only blocked_gpu_ids with gpus readings lacking per-entry busy key.
    obs_list = {
        "policy": "skip-busy",
        "status": "available",
        "blocked_gpu_ids": [0, 1],
        "busy_gpu_ids": [0, 1],
        "gpus": {"0": {"external_vram_mib": 2048}, "1": {"external_vram_mib": 3072}},
    }
    ev = summarize_external_vram_evidence(obs_list, free_gpu_ids=[0, 1, 2, 3])
    assert ev.disposition == "skip_busy_active"
    assert ev.excluded_busy_gpu_ids == (0, 1)
    assert ev.preferred_clean_gpu_ids == (2, 3)

    # Explicit empty blocked_gpu_ids=[] takes precedence over busy_gpu_ids.
    obs_empty_blocked = {
        "policy": "skip-busy",
        "status": "available",
        "blocked_gpu_ids": [],
        "busy_gpu_ids": [2],
        "gpus": {},
    }
    ev_empty = summarize_external_vram_evidence(obs_empty_blocked, free_gpu_ids=[0, 2])
    assert ev_empty.excluded_busy_gpu_ids == ()

    # Legacy status="fresh" rejected by default, accepted when Gather arming passes accepted_statuses.
    obs_fresh = {"policy": "skip-busy", "status": "fresh", "blocked_gpu_ids": [0]}
    assert summarize_external_vram_evidence(obs_fresh).disposition == "telemetry_unavailable"
    ev_fresh = summarize_external_vram_evidence(obs_fresh, accepted_statuses=GATHER_ARMING_ACCEPTED_VRAM_STATUSES)
    assert ev_fresh.disposition == "skip_busy_active"
    assert ev_fresh.excluded_busy_gpu_ids == (0,)

    # Omitted policy defaults to prefer-clean in order_free_gpus_by_external_vram only.
    obs_no_policy = {"status": "available", "gpus": {"0": {"busy": True}, "1": {"busy": False}}}
    assert order_free_gpus_by_external_vram([0, 1], obs_no_policy) == ([1, 0], [])
    assert summarize_external_vram_evidence(obs_no_policy, free_gpu_ids=[0, 1]).disposition == "observation_missing"
    assert summarize_external_vram_evidence(
        obs_no_policy, free_gpu_ids=[0, 1], default_policy=DEFAULT_EXTERNAL_VRAM_POLICY
    ).preferred_clean_gpu_ids == (1, 0)


def test_evaluate_policy_gpu_capacity_and_structural_snapshot() -> None:
    ok, c_struct, c_ext, reason = evaluate_policy_gpu_capacity(
        {
            "visible_status": "available",
            "visible_gpu_ids": [0, 1, 2],
            "draining_gpu_ids": [2],
            "external_vram": {"policy": "skip-busy", "status": "fresh", "blocked_gpu_ids": [0]},
        }
    )
    assert (ok, c_struct, c_ext, reason) == (True, 2, 1, None)

    now = datetime(2026, 12, 18, 0, 0, 0, tzinfo=timezone.utc)
    fresh_iso = now.isoformat().replace("+00:00", "Z")
    stale_iso = (now - timedelta(seconds=600)).isoformat().replace("+00:00", "Z")

    assert (
        evaluate_structural_gpu_capacity_snapshot(
            {
                "observed_at": fresh_iso,
                "registration_generation": "gen-1",
                "visible_status": "available",
                "visible_gpu_ids": [0, 1, 2, 3],
                "draining_gpu_ids": [3],
            },
            now_dt=now,
            max_age_seconds=300.0,
            skew_allowance=5.0,
            expected_generation="gen-1",
        )
        == 3
    )
    assert (
        evaluate_structural_gpu_capacity_snapshot(
            {
                "observed_at": stale_iso,
                "visible_status": "available",
                "visible_gpu_ids": [0, 1],
            },
            now_dt=now,
            max_age_seconds=300.0,
            skew_allowance=5.0,
        )
        is None
    )
    assert (
        evaluate_structural_gpu_capacity_snapshot(
            {
                "observed_at": fresh_iso,
                "visible_status": "pending",
                "gpu_policy": {"visible_status": "available", "visible_gpu_ids": [0, 1]},
                "visible_gpu_ids": [0, 1],
            },
            now_dt=now,
            max_age_seconds=300.0,
            skew_allowance=5.0,
        )
        is None
    )


def test_validate_machine_reservations_readonly_and_extract_external_vram() -> None:
    # Accepts mixed-version summary reservation items lacking publisher-only identity fields.
    ok, items = validate_machine_reservations_readonly([{"gpu_ids": [0, 1], "state": "active", "group_name": "g"}])
    assert ok is True
    assert len(items) == 1
    assert validate_machine_reservations_readonly([{"gpu_ids": [0], "state": []}]) == (False, ())
    assert extract_external_vram_mapping({"gpu_policy": {"external_vram": {"policy": "ignore"}}}) == {
        "policy": "ignore"
    }


def test_external_vram_input_order_ignore_busy_and_deep_immutability() -> None:
    # prefer-clean preserves candidate input order for both clean and busy subsets.
    obs = {
        "policy": "prefer-clean",
        "status": "available",
        "gpus": {
            "3": {"gpu_id": 3, "busy": True, "external_vram_mib": []},
            "1": {"gpu_id": 1, "busy": True, "external_vram_mib": 2048},
            "2": {"gpu_id": 2, "busy": False, "external_vram_mib": 0},
        },
    }
    ordered, excluded = order_free_gpus_by_external_vram([3, 1, 2], obs)
    assert ordered == [2, 3, 1]
    assert excluded == []

    # Invalid external_vram_mib=[] is sanitized to None (no mutable reference retained).
    ev = summarize_external_vram_evidence(obs, free_gpu_ids=[3, 1, 2])
    assert ev.gpu_vram_mib[3] is None
    assert ev.gpu_vram_mib[1] == 2048

    # policy='ignore' preserves test_gather_machine_capability contract: busy_gpu_ids=() and excluded_busy_gpu_ids=().
    ev_ignore = summarize_external_vram_evidence({**obs, "policy": "ignore"})
    assert ev_ignore.disposition == "ignore"
    assert ev_ignore.busy_gpu_ids == ()
    assert ev_ignore.excluded_busy_gpu_ids == ()


def test_malformed_statuses_and_policy_precedence_and_strict_snapshot_guards() -> None:
    from qqtools.plugins.qexp.runtime.gpu_resources import (
        agent_policy_contradicts_gpu,
        evaluate_strict_gpu_summary_snapshot,
    )

    # Unhashable status values fail closed without raising TypeError; require_visible_status rejects explicit None.
    for bad in ([], {}):
        assert evaluate_gpu_capacity_known({"visible_status": bad})[0] is False
        assert evaluate_gpu_capacity_known({"visible_status": "available", "discovery_status": bad})[0] is False
    assert evaluate_gpu_capacity_known({"visible_status": None}, require_visible_status=True)[0] is False

    # Agent-level external_vram and visible_gpu_ids precedence when gpu_section is also present.
    ok1, c_s1, c_e1, _ = evaluate_policy_gpu_capacity(
        agent_section={
            "gpu_policy": {"visible_status": "available", "visible_gpu_ids": [0, 1]},
            "external_vram": {"policy": "skip-busy", "status": "fresh", "blocked_gpu_ids": [0]},
        },
        gpu_section={"visible_status": "available", "visible_gpu_ids": [0, 1]},
    )
    assert (ok1, c_s1, c_e1) == (True, 2, 1)

    ok2, c_s2, c_e2, _ = evaluate_policy_gpu_capacity(
        agent_section={
            "gpu_policy": {"visible_status": "available"},
            "visible_gpu_ids": [0, 1],
        },
        gpu_section={"visible_status": "available", "visible_gpu_ids": [0]},
    )
    assert (ok2, c_s2, c_e2) == (True, 2, 2)

    # Conflicting gpu_section capacity_known=False fails closed even when agent_policy looks valid.
    ok3, _, _, _ = evaluate_policy_gpu_capacity(
        agent_section={"gpu_policy": {"visible_status": "available", "visible_gpu_ids": [0, 1]}},
        gpu_section={"capacity_known": False, "visible_status": "pending"},
    )
    assert ok3 is False

    # Interrupted publication contradiction detection.
    assert (
        agent_policy_contradicts_gpu(
            {"gpu_policy": {"visible_status": "available", "visible_gpu_ids": [0, 1], "reserved_gpu_ids": [0, 1]}},
            {"visible_status": "available", "visible_gpu_ids": [0, 1], "reserved_gpu_ids": []},
        )
        is True
    )
    assert (
        agent_policy_contradicts_gpu(
            {"gpu_policy": {"visible_status": "available", "visible_gpu_ids": [0, 1], "reserved_gpu_ids": [0]}},
            {"visible_status": "available", "visible_gpu_ids": [0, 1], "reserved_gpu_ids": [0]},
        )
        is False
    )

    # Strict snapshot requires matching non-empty signatures and valid reservation states, and freezes reservations.
    now = datetime(2026, 4, 15, 12, 0, 0, tzinfo=timezone.utc)
    iso = now.isoformat().replace("+00:00", "Z")
    base_gpu = {
        "observed_at": iso,
        "visible_status": "available",
        "visible_gpu_ids": [0, 1],
        "occupancy_signature": "sig1",
    }
    base_sum = {
        "observed_at": iso,
        "occupancy_signature": "sig1",
        "machine_reservations": [{"gpu_ids": [0], "state": "active"}],
    }
    snap = evaluate_strict_gpu_summary_snapshot(
        base_gpu, base_sum, now_dt=now, max_age_seconds=300.0, skew_allowance=5.0
    )
    assert snap is not None
    assert snap.reservations[0].state == "active"
    assert snap.reservations[0].gpu_ids == (0,)
    # Missing or wrong-type signature fails closed.
    assert (
        evaluate_strict_gpu_summary_snapshot(
            {**base_gpu, "occupancy_signature": None}, base_sum, now_dt=now, max_age_seconds=300.0, skew_allowance=5.0
        )
        is None
    )
    assert (
        evaluate_strict_gpu_summary_snapshot(
            base_gpu, {**base_sum, "occupancy_signature": 123}, now_dt=now, max_age_seconds=300.0, skew_allowance=5.0
        )
        is None
    )
    # Invalid / unhashable reservation states fail closed without TypeError.
    for bad_state in ("invalid", [], {}):
        bad_sum = {**base_sum, "machine_reservations": [{"gpu_ids": [0], "state": bad_state}]}
        assert (
            evaluate_strict_gpu_summary_snapshot(
                base_gpu, bad_sum, now_dt=now, max_age_seconds=300.0, skew_allowance=5.0
            )
            is None
        )
    # Malformed non-string / whitespace / invalid-char project_id or group_name fails closed; omitted project_id preserves physical snapshot.
    for bad_res in (
        {"gpu_ids": [0], "state": "active", "project_id": []},
        {"gpu_ids": [0], "state": "active", "project_id": " "},
        {"gpu_ids": [0], "state": "active", "project_id": "p "},
        {"gpu_ids": [0], "state": "active", "project_id": "p1", "group_name": []},
        {"gpu_ids": [0], "state": "active", "project_id": "p1", "group_name": {}},
        {"gpu_ids": [0], "state": "active", "project_id": "p1", "group_name": " G"},
        {"gpu_ids": [0], "state": "active", "project_id": "p1", "group_name": "G/"},
    ):
        bad_id_sum = {**base_sum, "machine_reservations": [bad_res]}
        assert (
            evaluate_strict_gpu_summary_snapshot(
                base_gpu, bad_id_sum, now_dt=now, max_age_seconds=300.0, skew_allowance=5.0
            )
            is None
        )
    assert snap.reservations[0].project_id is None

    # Structural snapshot precedence rejects contradictory top-level or nested GPU lists in both recovery and strict claim.
    for contradictory_gpu in (
        {**base_gpu, "visible_gpus": [0, 1], "gpu_policy": {"visible_status": "available", "visible_gpu_ids": [0]}},
        {**base_gpu, "visible_gpus": [0, 1], "gpu_policy": {"visible_status": "available", "visible_gpu_ids": []}},
        {
            **base_gpu,
            "visible_gpus": [0, 1],
            "gpu_policy": {"visible_status": "available", "visible_gpu_ids": [0, 1, 2]},
        },
        {**base_gpu, "visible_gpus": [0], "visible_gpu_ids": [0, 1]},
        {**base_gpu, "visible_gpus": [0, 1, 2], "visible_gpu_ids": [0, 1]},
    ):
        assert (
            evaluate_structural_gpu_capacity_snapshot(
                contradictory_gpu, now_dt=now, max_age_seconds=300.0, skew_allowance=5.0
            )
            is None
        )
        assert (
            evaluate_strict_gpu_summary_snapshot(
                contradictory_gpu, base_sum, now_dt=now, max_age_seconds=300.0, skew_allowance=5.0
            )
            is None
        )

    # Coherent unknown capacity between agent.gpu_policy and gpu.json is NOT a contradiction.
    for status_pair in (
        {"visible_status": "pending"},
        {"visible_status": "unavailable"},
        {"visible_status": "empty", "discovery_status": "unavailable"},
    ):
        assert agent_policy_contradicts_gpu({"gpu_policy": status_pair}, status_pair) is False

    # Interrupted external-VRAM-only publication (both present AND first-appearance blocking) IS detected.
    assert (
        agent_policy_contradicts_gpu(
            {
                "gpu_policy": {
                    "visible_status": "available",
                    "visible_gpu_ids": [0, 1],
                    "external_vram": {"policy": "skip-busy", "status": "available", "blocked_gpu_ids": [1]},
                }
            },
            {
                "visible_status": "available",
                "visible_gpu_ids": [0, 1],
                "external_vram": {"policy": "skip-busy", "status": "available", "blocked_gpu_ids": []},
            },
        )
        is True
    )
    assert (
        agent_policy_contradicts_gpu(
            {
                "gpu_policy": {
                    "visible_status": "available",
                    "visible_gpu_ids": [0, 1],
                    "external_vram": {"policy": "skip-busy", "status": "available", "blocked_gpu_ids": [1]},
                }
            },
            {"visible_status": "available", "visible_gpu_ids": [0, 1]},
        )
        is True
    )

    # Defensive copy of MappingProxyType backing dict, non-ASCII digit keys ("²"), and oversized numeric keys.
    from types import MappingProxyType

    from qqtools.plugins.qexp.runtime.gpu_resources import ExternalVramEvidence

    backing: dict[int, int | None] = {0: 1024}
    ev_proxy = ExternalVramEvidence(
        "prefer-clean", "available", True, None, "prefer_clean", (), (), (), 1024, MappingProxyType(backing)
    )
    backing[0] = 9999
    assert ev_proxy.gpu_vram_mib[0] == 1024
    ev_unicode = summarize_external_vram_evidence(
        {
            "policy": "skip-busy",
            "status": "available",
            "gpus": {
                "²": {"busy": True, "external_vram_mib": 2048},
                "9" * 5000: {"busy": True, "external_vram_mib": 2048},
            },
        }
    )
    assert ev_unicode.excluded_busy_gpu_ids == ()

    # Invalid GPU-map key ("9"*5000 or "²") must NOT suppress valid blocked_gpu_ids list fallback.
    for bad_key in ("9" * 5000, "²"):
        mixed_vram = {
            "policy": "skip-busy",
            "status": "available",
            "blocked_gpu_ids": [1],
            "gpus": {"1": {"external_vram_mib": 2048}, bad_key: {"busy": True}},
        }
        assert summarize_external_vram_evidence(mixed_vram).excluded_busy_gpu_ids == (1,)
        assert order_free_gpus_by_external_vram([0, 1], mixed_vram) == ([0], [1])
        assert evaluate_policy_gpu_capacity(
            agent_section={
                "gpu_policy": {"visible_status": "available", "visible_gpu_ids": [0, 1], "external_vram": mixed_vram}
            }
        ) == (True, 2, 1, None)
        assert (
            agent_policy_contradicts_gpu(
                {"gpu_policy": {"visible_status": "available", "visible_gpu_ids": [0, 1], "external_vram": mixed_vram}},
                {"visible_status": "available", "visible_gpu_ids": [0, 1]},
            )
            is True
        )
