# The Silicon Conductor

*A tiny GPU driver stack.*

A small GPU driver stack in C++17, from a Direct3D-style API down to a simulated
tile-based GPU. It runs on any machine with no real GPU: the "hardware" is
simulated in software. The point is the layers in between, and the problems
each one solves.

![A frame rendered by the simulated GPU](docs/frame0.png)

```
 application         Device / Context API: buffers, textures, pipelines, draws
     |
 user-mode driver    validation (debug layer), state tracking, packet encoding
     |  command buffer (32-bit packets)
 kernel-mode driver  command validation, GPU memory + page tables, fences,
     |               scheduling between contexts, fault recovery
     |  hardware ring
 simulated GPU       command processor, MMU + TLB, vertex processing,
                     clipping, tile binning, multi-core tile rendering
```

## What each layer does

**User-mode driver** (`src/umd`)
- Checks every draw the way a debug layer does: missing state, depth test with
  no depth buffer, index ranges past the buffer, mismatched target sizes. A bad
  draw is dropped with a message instead of reaching the GPU.
- Tracks state: what the app asked for and what the GPU already has. Only
  changes are encoded, so re-setting the same pipeline or buffer costs nothing.
  In each demo frame, 22 packets are sent and 12 redundant ones are skipped.
- Encodes the result into a command buffer of 32-bit packets (`src/common/packets.h`).

**Kernel-mode driver** (`src/kmd`)
- **Never trusts user mode.** Every command buffer is validated before the GPU
  sees it: opcodes, packet lengths, and every GPU address against the
  allocation it claims to be in, including permissions and use-after-free.
  It validates first and then copies the commands into memory user mode
  cannot change, so nothing can be swapped in after the check.
- **GPU memory:** a buddy allocator over physical pages and a two-level GPU page
  table. Large allocations are split into power-of-two blocks that need not be
  contiguous. Each allocation is followed by an unmapped guard page, so an
  overrun faults instead of reading the neighbour.
- **Deferred free:** memory the GPU may still be using is released only after
  the fences of the work that could use it have passed.
- **Submission and scheduling:** per-context fence timelines, a fixed-size
  hardware ring, and a scheduler that picks the highest-priority context and
  round-robins between equals.
- **Fault recovery:** when the GPU reports a page fault, only the guilty context
  is reset (its queued work dropped, its fences signalled, later submits
  refused). Other contexts keep running.

**Simulated GPU** (`src/gpu`)
- A command processor thread pulls jobs from the ring and decodes packets out of
  GPU memory through the **MMU** (a 16-entry TLB, page walks on a miss, and a
  flush when the driver unmaps pages).
- Vertex fetch through the MMU, a fixed vertex shader, and a post-transform
  vertex cache.
- Near-plane clipping, perspective divide, viewport transform, back-face culling.
- **Tile-based rendering**, in the style of mobile GPUs: triangles are binned into
  16x16 tiles, then several "shader cores" (threads) render tiles in local tile
  memory. Each tile is written to memory once, and a clear at the start of a
  pass becomes a load operation that costs no memory traffic.
- Rasterization uses fixed-point edge functions with the **top-left fill rule**,
  plus perspective-correct interpolation, depth testing and Lambert lighting.

## Build and run

```sh
cmake -S . -B build
cmake --build build -j
./build/tgd_tests                              # unit tests across all layers
python -m pytest tests/system -v               # end-to-end system tests (Python)
./build/tgd_demo --frames 3 --out .            # writes frame0.png ... and frame0.cmdbuf
./build/tgd_demo --trace                       # print what each layer does
./build/tgd_demo --fault                       # inject a GPU page fault
./build/tgd_cmddump frame0.cmdbuf              # decode a captured command buffer
```

Sanitizer builds: `-DTGD_SANITIZE=ON` (AddressSanitizer + UBSan) and `-DTGD_TSAN=ON`
(ThreadSanitizer). The tests and the demo run clean under both.

Sample output of `tgd_cmddump`:

```
000000  SET_RENDER_TARGET va=0x1001a000 640x480
000020  SET_DEPTH_TARGET va=0x10274000 640x480
000040  CLEAR_COLOR rgba=#ff1f1412
000048  CLEAR_DEPTH depth=1.000
000056  SET_PIPELINE cull=none depthTest=1 depthWrite=1 shading=lambert
...
000880  DRAW_INDEXED count=36 first=0 baseVertex=0
```

And `tgd_demo --fault`:

```
[kmd] GPU fault in context 0: page fault on read at VA 0x1abb2500 (unmapped page)
      while fetching vertex 5000000. Context reset.
next submit on that context: rejected (context lost)
```

## Tests

There are two levels of tests, and CI runs both on every push in three builds:
release, AddressSanitizer and ThreadSanitizer (`.github/workflows/ci.yml`).

**System tests** (`tests/system`, Python and pytest) treat the stack as a black
box. They run the real programs and check what comes out:
- every frame is written, at the right size, with the scene in it
- each frame matches a golden image (with a small tolerance for compiler
  differences), so a rendering regression fails the build
- rendering is deterministic even though tiles are drawn by several threads
- the statistics stay healthy: no dropped draws, rejected submissions or
  faults, state filtering still working, TLB hit rate above 90%, and clears
  done without memory reads
- fault injection resets only the faulting context, and the process survives
- the trace shows every job submitted, started and signalled, in that order
- the command-buffer decoder handles captured frames and rejects corrupt files
- bad command-line arguments fail cleanly

The suite was checked against planted bugs: a broken fill rule fails the unit
tests, and wrong lighting fails the golden-image test.

**Unit tests** (`tests/tests.cpp`) cover the buddy allocator, page table and guard pages, packet
encoding, the UMD's state filtering and debug layer, every kind of command
buffer the KMD must reject, fence ordering, scheduler priority, deferred free,
the top-left fill rule (two triangles sharing an edge cover every pixel exactly
once), culling, an end-to-end depth test, and a GPU fault that resets only one
context.

## What is simplified

This is a model, not a real driver. The shaders are fixed-function, there is one
vertex format, no blending or textures, and the "kernel" is a library in the same
process. Real drivers have the same layers and the same problems: untrusted
input, memory the GPU still uses, work from many processes, and recovering from
a GPU fault. That is what this project explores.

## Layout

```
src/common   packet format, math, PNG writer
src/umd      user-mode driver and API
src/kmd      kernel-mode driver: memory, page table, scheduling, fences
src/gpu      simulated GPU: command processor, MMU, rasterizer, tiling
demo/        scene rendering demo
tools/       cmddump command buffer decoder
tests/       tests
```
