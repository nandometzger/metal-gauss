"""Every MPS command buffer is fetched on torch's MPS queue (#47).

torch 2.15's getCommandBuffer() asserts it runs on that queue and kills the
process with SIGTRAP otherwise. Older torches accept either order, and CI pins
torch < 2.15 for an unrelated reason (#41), so no test that runs a kernel can
catch a launch written the old way. #44 added one anyway. This reads the
sources instead: it needs no GPU and no torch.
"""

from __future__ import annotations

from pathlib import Path

CSRC = Path(__file__).resolve().parents[1] / "metal_gauss" / "csrc"
CALL = "torch::mps::get_command_buffer()"


def launches_fetched_off_the_queue(source: str) -> list[int]:
    """Line numbers of fetches whose previous code line is not a dispatch_sync."""
    bad, previous = [], ""
    for number, line in enumerate(source.splitlines(), start=1):
        code = line.strip()
        if CALL in code and "dispatch_sync(" not in previous:
            bad.append(number)
        if code and not code.startswith("//"):
            previous = code
    return bad


def test_every_command_buffer_is_fetched_inside_dispatch_sync():
    sources = sorted(CSRC.glob("*.mm"))
    assert sources, f"no .mm sources under {CSRC}"
    for path in sources:
        text = path.read_text()
        bad = launches_fetched_off_the_queue(text)
        assert not bad, (f"{path.name}: lines {bad} fetch the command buffer before"
                         " dispatch_sync; move it inside the block (#47)")


def test_the_check_catches_the_old_order():
    old = ("id<MTLCommandBuffer> cb = torch::mps::get_command_buffer();\n"
           "dispatch_sync(torch::mps::get_dispatch_queue(), ^{\n")
    new = ("dispatch_sync(torch::mps::get_dispatch_queue(), ^{\n"
           "    id<MTLCommandBuffer> cb = torch::mps::get_command_buffer();\n")
    assert launches_fetched_off_the_queue(old) == [1]
    assert launches_fetched_off_the_queue(new) == []
