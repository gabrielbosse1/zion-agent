from zion_agent.resources import (
    MODEL_FOOTPRINTS,
    MemoryMonitor,
    bytes_to_mb,
    check_resources,
    detect_capabilities,
)


def test_bytes_to_mb():
    assert bytes_to_mb(1024 * 1024) == 1.0
    assert bytes_to_mb(0) == 0.0


def test_snapshot_fields_and_history_bound():
    mon = MemoryMonitor(history_size=5)
    for _ in range(8):
        snap = mon.snapshot()
    assert snap.process_rss_mb > 0
    assert snap.system_total_mb > 0
    assert snap.system_available_mb >= 0
    assert 0 <= snap.system_used_percent <= 100
    assert len(mon.history()) == 5
    assert mon.peak_rss_mb >= snap.process_rss_mb
    d = snap.to_dict()
    assert set(d) >= {"process_rss_mb", "system_available_mb", "process_cpu_percent", "thread_count"}


def test_background_sampler_is_bounded_and_stoppable():
    mon = MemoryMonitor(history_size=10)
    mon.start_sampling(0.05)
    mon.start_sampling(0.05)  # idempotent
    import time

    time.sleep(0.25)
    mon.stop_sampling()
    n = len(mon.history())
    assert 1 <= n <= 10
    time.sleep(0.1)
    assert len(mon.history()) == n


def test_check_resources_blocks_when_ram_insufficient():
    mon = MemoryMonitor()
    # Ask for far more RAM than any 8 GB machine has.
    res = check_resources(mon, "huge model", 10_000_000, reserve_mb=700)
    assert res.ok is False
    assert "RAM available" in res.reason or "available" in res.reason
    assert res.required_mb == 10_000_000


def test_check_resources_allows_small_request_and_respects_override():
    mon = MemoryMonitor()
    ok = check_resources(mon, "tiny", 1, reserve_mb=0)
    assert ok.ok is True
    blocked = check_resources(mon, "huge", 10_000_000, reserve_mb=700)
    assert blocked.ok is False
    overridden = check_resources(mon, "huge", 10_000_000, reserve_mb=700, override=True)
    assert overridden.ok is True and "WARNING" in overridden.reason


def test_check_resources_process_budget():
    mon = MemoryMonitor()
    blocked = check_resources(mon, "sub", 10, reserve_mb=0, process_budget_mb=1)
    assert blocked.ok is False
    assert "budget" in blocked.reason


def test_capability_detection_never_raises_and_reports_target():
    caps = detect_capabilities()
    for key in (
        "platform",
        "python",
        "cpu_count",
        "ram_total_gb",
        "cuda_device_present",
        "packages",
        "can_interfaces",
        "video_devices",
        "display",
    ):
        assert key in caps
    assert caps["cpu_count"] >= 1
    assert isinstance(caps["packages"], dict)
    assert "torch" in caps["packages"] and "mujoco" in caps["packages"]


def test_model_footprints_document_sam31_and_smolvla():
    sam = MODEL_FOOTPRINTS["sam3.1"]
    assert sam.params_millions > 800
    assert sam.weight_mb_by_dtype["bfloat16"] > 1500
    assert sam.required_free_ram_mb >= 3500 and sam.default_dtype == "float32" and sam.measured_local is True
    vla = MODEL_FOOTPRINTS["smolvla"]
    assert vla.params_millions >= 400
    assert vla.default_dtype in vla.weight_mb_by_dtype
