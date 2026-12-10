"""End-to-end tests of the whole stack, from the API down to the simulated GPU.

Run with:  python -m pytest tests/system -v
"""

import re

import pytest

from conftest import GOLDEN
from pngtools import diff, read_png

WIDTH, HEIGHT = 640, 480
CLEAR_COLOR = (18, 20, 31)  # the demo's background, from clearColor(0.07, 0.08, 0.12)


# ------------------------------------------------------------------ unit tests

def test_unit_tests_pass(binaries, run):
    r = run(binaries["tgd_tests"])
    assert r.code == 0, r.out
    assert re.search(r"\b0 failed checks", r.out)
    assert "[FAIL]" not in r.out


# --------------------------------------------------------------- rendering

@pytest.mark.parametrize("frames", [1, 2, 4])
def test_demo_writes_every_frame(binaries, run, tmp_path, frames):
    r = run(binaries["tgd_demo"], "--frames", str(frames), "--out", str(tmp_path))
    assert r.code == 0, r.err
    for i in range(frames):
        img = read_png(tmp_path / f"frame{i}.png")
        assert (img.width, img.height) == (WIDTH, HEIGHT)
    assert not (tmp_path / f"frame{frames}.png").exists()


def test_frame_matches_golden_image(binaries, run, tmp_path):
    r = run(binaries["tgd_demo"], "--frames", "1", "--out", str(tmp_path))
    assert r.code == 0, r.err
    got = read_png(tmp_path / "frame0.png")
    want = read_png(GOLDEN / "frame0.png")
    # A tiny tolerance absorbs floating-point differences between compilers.
    assert diff(got, want) < 0.001, "rendered frame differs from the golden image"


def test_frame_has_scene_content(binaries, run, tmp_path):
    run(binaries["tgd_demo"], "--frames", "1", "--out", str(tmp_path))
    img = read_png(tmp_path / "frame0.png")
    assert img.pixel(2, 2)[:3] == CLEAR_COLOR, "background should be the clear color"
    assert img.pixel(WIDTH // 2, HEIGHT - 20)[:3] != CLEAR_COLOR, "floor should cover the bottom"
    opaque = all(img.pixels[i + 3] == 255 for i in range(0, len(img.pixels), 4))
    assert opaque, "every pixel should be written with full alpha"


def test_rendering_is_deterministic(binaries, run, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    run(binaries["tgd_demo"], "--frames", "2", "--out", str(a))
    run(binaries["tgd_demo"], "--frames", "2", "--out", str(b))
    for i in range(2):
        # Tiles are rendered by several threads in any order; the result must not change.
        assert read_png(a / f"frame{i}.png").pixels == read_png(b / f"frame{i}.png").pixels


# -------------------------------------------------------------- statistics

def test_statistics_are_healthy(binaries, run, tmp_path):
    r = run(binaries["tgd_demo"], "--frames", "3", "--out", str(tmp_path))
    assert r.stat(r"dropped (\d+)") == 0
    assert r.stat(r"rejected (\d+)") == 0
    assert r.stat(r"GPU faults (\d+)") == 0
    assert r.stat(r"redundant state packets skipped (\d+)") > 0, "state filtering stopped working"
    assert r.stat(r"jobs completed (\d+)") == r.stat(r"submissions (\d+) \(rejected")
    assert r.stat(r"TLB hit rate ([\d.]+)%") > 90
    assert r.stat(r"([\d.]+) MB loaded") == 0, "clears should be tile load ops, not memory reads"


# ---------------------------------------------------------- fault handling

def test_fault_injection_resets_only_the_context(binaries, run, tmp_path):
    r = run(binaries["tgd_demo"], "--frames", "1", "--fault", "--out", str(tmp_path))
    assert r.code == 0, "a GPU fault must not crash the process"
    assert "was reset by the kernel driver: page fault" in r.out
    assert "next submit on that context: rejected (context lost)" in r.out
    assert r.stat(r"GPU faults (\d+)") == 1
    assert "[kmd] GPU fault in context 0" in r.err
    # The frame rendered before the fault is still intact.
    assert read_png(tmp_path / "frame0.png").width == WIDTH


# ------------------------------------------------------------------- trace

def test_trace_shows_every_layer_in_order(binaries, run, tmp_path):
    r = run(binaries["tgd_demo"], "--frames", "3", "--trace", "--out", str(tmp_path))
    assert r.code == 0
    lines = r.err.splitlines()
    submitted = [int(m.group(1)) for m in map(re.compile(r"\[kmd\] context 0 submitted \d+ words -> fence (\d+)").search, lines) if m]
    started = [int(m.group(1)) for m in map(re.compile(r"\[gpu\] start job: context 0 fence (\d+)").search, lines) if m]
    signalled = [int(m.group(1)) for m in map(re.compile(r"\[kmd\] fence (\d+) of context 0 signalled").search, lines) if m]
    assert submitted == started == signalled == [1, 2, 3]
    # Each job must start after it was submitted and be signalled after it started.
    for f in submitted:
        s = next(i for i, l in enumerate(lines) if f"-> fence {f}" in l)
        g = next(i for i, l in enumerate(lines) if f"context 0 fence {f} " in l)
        d = next(i for i, l in enumerate(lines) if f"fence {f} of context 0 signalled" in l)
        assert s < g < d


# ----------------------------------------------------------------- cmddump

def test_cmddump_decodes_a_captured_frame(binaries, run, tmp_path):
    run(binaries["tgd_demo"], "--frames", "1", "--out", str(tmp_path))
    r = run(binaries["tgd_cmddump"], str(tmp_path / "frame0.cmdbuf"))
    assert r.code == 0, r.out
    ops = [line.split()[1] for line in r.out.splitlines() if not line.startswith("--")]
    assert ops[:4] == ["SET_RENDER_TARGET", "SET_DEPTH_TARGET", "CLEAR_COLOR", "CLEAR_DEPTH"]
    assert ops.count("DRAW_INDEXED") == 4
    assert "SIGNAL_FENCE" not in ops, "user-mode command buffers never contain fences"
    size = (tmp_path / "frame0.cmdbuf").stat().st_size
    assert f"{size} bytes" in r.out


@pytest.mark.parametrize("payload", [b"\xff\xff\x00\x00", b"\x09\x00\x09\x00\x00\x00\x00\x00", b"\x01"])
def test_cmddump_rejects_corrupt_input(binaries, run, tmp_path, payload):
    bad = tmp_path / "bad.cmdbuf"
    bad.write_bytes(payload)
    r = run(binaries["tgd_cmddump"], str(bad))
    if len(payload) % 4 == 0:
        assert r.code == 1 and "malformed" in r.out
    else:
        assert r.code == 0 and "0 packets" in r.out  # a trailing partial word is ignored


# ------------------------------------------------------------ command line

def test_bad_arguments_print_usage(binaries, run):
    r = run(binaries["tgd_demo"], "--bogus")
    assert r.code == 2
    assert "usage:" in r.err


def test_cmddump_missing_file(binaries, run, tmp_path):
    r = run(binaries["tgd_cmddump"], str(tmp_path / "nope.cmdbuf"))
    assert r.code == 1
    assert "cannot open" in r.err
