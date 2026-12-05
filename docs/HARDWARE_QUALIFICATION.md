<!-- SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Physical-GPU execution qualification

The Windows PowerShell 7 appliance in `tools/hardware/qualify.ps1` runs the
existing native Sc/PCM/Dy scene cases through their production Vulkan and
D3D12 compute paths. It does not introduce a benchmark scene scheduler,
separate solver, or alternative runtime ownership.

## Preparation

Build the source-GPU scene fixture as an **instrumented Release-optimization
variant**, with the independent native core. Separate build directories keep
profiling compilation and query resources out of normal Release binaries:

```powershell
cmake -S . -B build-profile-vulkan -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DFYZZXYZZY_BUILD_VULKAN=ON -DFYZZXYZZY_BUILD_D3D12=OFF `
  -DFYZZXYZZY_ENABLE_PHYSX_SOURCE=OFF `
  -DFYZZXYZZY_BUILD_SOURCE_GPU_TESTS=ON `
  -DFYZZXYZZY_PROFILE_GPU=ON
cmake --build build-profile-vulkan --target fyzzxyzzy_source_sc_gpu_pcm_scene --parallel 8

cmake -S . -B build-profile-d3d12 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DFYZZXYZZY_BUILD_VULKAN=OFF -DFYZZXYZZY_BUILD_D3D12=ON `
  -DFYZZXYZZY_ENABLE_PHYSX_SOURCE=OFF `
  -DFYZZXYZZY_BUILD_SOURCE_GPU_TESTS=ON `
  -DFYZZXYZZY_PROFILE_GPU=ON
cmake --build build-profile-d3d12 --target fyzzxyzzy_source_sc_gpu_pcm_scene_d3d12 --parallel 8
```

Use a development shell with MSVC and DXC accessible, and a Vulkan SDK for
the Vulkan build. Normal Release builds omit the profiling option (OFF by
default), so no tracepoint, timestamp-query or telemetry-buffer code is
included. The appliance checks the requested instrumentation mode against
both CMake caches.

## Run

For the normal Release baseline, build the same scene targets in separate
`build-native` and `build-native-d3d12` directories using the preparation
commands with `-DFYZZXYZZY_PROFILE_GPU=OFF` and the corresponding build
paths. Run the Release baseline before the instrumented suite:

```powershell
pwsh -NoProfile -File tools/hardware/qualify.ps1 -Backend Both -Uninstrumented -Scale
```

The instrumented run uses the same cases and assertions:

```powershell
pwsh -NoProfile -File tools/hardware/qualify.ps1 -Backend Both -Scale
```

The default uses `build-profile-vulkan` and `build-profile-d3d12`. To override:

```powershell
pwsh -NoProfile -File tools/hardware/qualify.ps1 `
  -VulkanBuild build-profile-vulkan -D3D12Build build-profile-d3d12 `
  -OutputDirectory build-hardware-evidence -Samples 7 -WarmupRuns 2 -Scale
```

Use `-Backend Vulkan` or `-Backend D3D12` for isolated diagnosis. A
single production-fixture scenario can be rerun without executing the full
suite:

```powershell
pwsh -NoProfile -File tools/hardware/qualify.ps1 -Backend Vulkan -Scenario wide_islands_diagnose
```

The diagnostic compares ordinary CPU execution, GPU SAP/PCM with CPU Dy, and
GPU SAP/PCM with GPU Dy for the same wide connected-island scene. To isolate
friction rows from retained strong-friction anchors, repeat it with
`-Scenario wide_islands_diagnose_no_friction` and
`-Scenario wide_islands_diagnose_no_strong_friction`. Each diagnostic
records body-state, contact-geometry, normal-impulse, friction-impulse,
and anchor differences.
The corresponding 10,240-body connected-island diagnostics are
`wide_islands_diagnose_10k`, `wide_islands_diagnose_10k_no_friction`,
and `wide_islands_diagnose_10k_no_strong_friction`. They retain the scale
fixture's numerical and scheduling assertions.
A targeted run preserves its raw log and trace records without sampling
summaries. Add `-Benchmark` to run correctness, warm-ups and samples for
one qualification workload and generate the same reports as the full suite:

```powershell
pwsh -NoProfile -File tools/hardware/qualify.ps1 -Backend Vulkan `
  -Scenario hardware_scene_10k -Benchmark -Samples 7 -WarmupRuns 2
```

Omit `-Scale` for the core suite only. Each backend executes correctness cases
once, then separate warm-up and sampled repetitions of selected execution
patterns. A failure stops execution immediately and retains the failure log.

Completed evidence can be summarized again without rerunning a scenario or
rebuilding a shader:

```powershell
pwsh -NoProfile -File tools/hardware/qualify.ps1 `
  -SummarizeEvidence 'build-hardware-evidence\YYYYMMDDTHHMMSSZ'
```

The report-only path reads `runs.jsonl` and `trace.jsonl` and writes
`summary.json` and `stages.json` in that directory. Use `-Uninstrumented`
with `-SummarizeEvidence` for a normal Release run; it produces only
`summary.json`. Run and summary records identify their instrumentation mode.
The run logs, raw trace and provenance remain unchanged.

The appliance enforces physical-device creation in both backends.
`FYZZXYZZY_D3D12_REQUIRE_HARDWARE=1` rejects D3D12 software adapters.
`FYZZXYZZY_VULKAN_REQUIRE_HARDWARE=1` rejects Vulkan CPU, virtual and
other non-integrated/non-discrete devices. It also rejects an inherited
`FYZZXYZZY_D3D12_FORCE_WARP=1`. Every scene invocation reports the
backend-selected adapter, numerical device limits and UMA classification.

## Workload and evidence

The correctness run covers production-World 1K independently contacting bodies,
integrated Scene contact and device admission, the indirect API,
packed independent contact and joint islands, coupled PCM/Gu/1D rigid
solving, CPU/GPU Dy switching,
plane-only PCM, solver recovery, free integration, finite and convex
geometry, aggregate coupling, mixed producers, wide islands and
nonresponding constraints. With `-Scale`, it adds a production-World 10K contacting-body
comparison and 10K star-island and wide-island cases. These stress tests retain the fixture's assertions;
they do not downsize the simulation to achieve a pass.

Results are written beneath `build-hardware-evidence/<UTC timestamp>/`:

- `metadata.json`: host OS, graphics drivers, source revision, build paths,
  run parameters.
- `runs.jsonl`: backend, scenario, phase, process-wall duration, selected
  adapter, qualification result and failure reason, per-frame
  `FYZZXYZZY_METRIC` fields and corresponding log.
- `trace.jsonl`: frame-correlated CPU/main-and-worker phase spans,
  source queue waits, stage transfer and scheduling counts, named GPU command
  segments, logical buffer creation/retirement, and deferred buffer `defer`/
  `reclaim` events at retirement and observed fence completion. These events
  report buffer extents, not driver residency. Committed-frame counters
  include device heap root reservations, active broadphase/narrowphase/solver
  allocations, interval high-water marks of charged device heap bytes and
  reserved roots, and PCM witness-transfer sizes. Backend counters distinguish
  intra-batch table reuse from native descriptor pool/heap creation, pool
  reset, allocated Vulkan sets and rewritten descriptor slots. Ordered and
  standalone transfers have GPU command timestamps. Every record identifies its
  scenario and run; frame-owned records carry a trace ID.
- `summary.json`: sampled whole-process p50/p95/p99 for each profiled case,
  plus separate whole-scene frame percentiles for CPU Dy, GPU Dy with
  host admission, and GPU Dy with device admission at 1K/10K bodies.
- `stages.json`: sampled per-stage CPU-scope and GPU-command-segment
  p50/p95/p99, grouped by API, workload and Dy executor. Hardware-scene
  traces distinguish early device admission from host admission. Frames
  without an admission counter are classified separately only when the
  completed-frame solver task, body and descriptor counts are all zero.
  CPU scopes can nest and GPU segments include dependencies; their totals
  must not be added as independent portions of a frame.
- Individual logs: full correctness diagnostics and native scene metrics.

The hardware-scene fixture creates equivalent production Worlds
sequentially, with the same GPU broadphase and PCM stages: CPU Dy,
GPU Dy with host admission, and GPU Dy with device admission. Each World
owns only its own context. It
measures 48 completed frames at 1K bodies or 16 at 10K, after four warm-up
frames, and checks all final body positions and velocities. Its p50/p95/p99
are **whole-scene step** durations inclusive of host work, transfers and
synchronization. Every measured frame is retained for cross-run percentiles.
It uses one static platform and isolated dynamic contacts;
actor count and contact complexity are reported separately from the wide
constraint workloads. Sampled runs alternate the CPU/GPU executor order to
reduce systematic thermal and startup-order bias.

The coupled-solver fixture additionally measures eleven in-process CPU/GPU
steps per solver mode and reports p50/p90, contact/friction/pose errors,
upload/download bytes, dispatch counts and saved preparation. The script's
p50/p95/p99 are **whole-process** timings that include startup and pipeline
setup. Separately, the profiling variant captures GPU command timestamp
segments within the actual Vulkan/D3D12 submission, and resolves them only
at the existing completion fence. Traces are buffered during simulation
and written when each process exits, so log output does not inflate measured
frame time. Segmented trace storage grows to fit the measured workload;
allocation failure is reported and fails qualification rather than silently
producing incomplete data. Timestamp segments include queue-local
ordering/barrier costs; they are not isolated ALU kernel time. GPU clocks
are not calibrated to the host clock, so do not reconstruct precise CPU/GPU
overlap from these timestamps alone.

## Execution architecture qualification inventory

The first physical-device baseline must exercise the following ownership and
scheduling patterns. Use the listed production fixture scenarios and inspect
their existing numerical checks together with the indicated evidence.

| Responsibility | Scenario | Evidence |
| --- | --- | --- |
| SAP overlap, dirty bounds and rejection | `sap_overlap`, `compound_shapes` | Rebuild and publication behavior |
| Witness and resident admission | `scene`, `device_admission`, `device_admission_scene` | Host joins, device task extents, rejected transactions, retained connectivity |
| Mixed and joint-only resident topology | `device_admission_mixed_scene`, `device_admission_joint_scene` | Compact/wide selection, retained scheduling, materialized row extents |
| Packed and exclusive numerical ownership | `host_packed`, `sphere_solver`, `compound_solver`, `dual_hub` | Solver-body and row storage, preparation, joint/contact outcomes |
| Dependent numerical runs | `wide_islands`, `zero_response_wide`, `star_island` | Local runs, partition ordering, biased motion, dispatches and publication |
| Contact geometry and friction | `friction_normal`, `convex_finite`, `convex_plane`, `coupled_stack` | Normal and tangent impulses, anchor lifetime, geometry |
| Independent integration and mixed producers | `free_integration`, `mixed_solver`, `dy_switch`, `aggregate_coupled` | Actor state, source lifetime, numerical ownership and transfers |
| Whole-frame scaling | `hardware_scene_1k`, `hardware_scene_10k`, `wide_islands_10k`, `star_island_10k` | Frame distribution, device time, host waits and memory traffic |

The appliance enables Dy pipeline-construction metrics and retains shader
binary size and creation wall time in the scenario logs and run metrics.
Separate these cold-path costs from warmed frame measurements. Inspect
hardware compiler register use, spills/private memory, occupancy and memory
traffic for the specialized fused, packed, wide and auxiliary kernels.
In particular, compare bounded joint-row indexing and retained contact
working sets on the physical device before selecting further shader changes.
A small shader binary is not a throughput acceptance criterion.

Add `-DyDisassembly` to a D3D12 or Both qualification run to retain DXIL
disassembly for the built Dy shader bundles under `dy-disassembly/` in
the evidence directory. The build's configured DXC performs the dump
before any timed scene execution. DXIL is compiler IR, not native ISA;
driver register allocation, spills and occupancy require native profiling.

## Targeted execution comparison

Run the packed, mixed-admission, free-flight and 10K production cases on
both backends with instrumented Release builds. Compare against evidence
from the same scenarios, adapter and instrumentation mode.

```powershell
foreach ($scenario in @('host_packed', 'device_admission_mixed_scene',
                        'free_integration', 'hardware_scene_10k')) {
    pwsh -NoProfile -File tools/hardware/qualify.ps1 -Backend Both `
      -Scenario $scenario -Benchmark -Samples 3 -WarmupRuns 1
    if ($LASTEXITCODE -ne 0) { throw "Qualification failed: $scenario" }
}
```

Inspect `dy.integration_record_bytes`, `dy.free_candidate_scan_rows`,
`dy.free_candidate_ordinal_bytes`, `dy.actor_view_bytes` and
`dy.joint_view_bytes` alongside mapped input/result sizes, actor-local and
joint upload traffic, CPU preparation and result-join spans. View bytes
describe binding extents, not physical residency or bytes transferred.
Use the 10K whole-frame metrics rather than process wall time for the
steady-state comparison. Run the complete scaled correctness suite before
accepting the physical baseline.

## Initial physical baseline

The scaled production suite completed on December 5, 2026, on AMD
Radeon 8060S (driver 32.0.32015.7029), using five samples and two warmups
per benchmark. Both normal Release and instrumented Release completed
192 successful executions each: 33 correctness cases, 18 warmups and
45 samples per backend.

| Device-admitted whole-step latency (Release) | Vulkan P50/P95/P99 (ms) | D3D12 P50/P95/P99 (ms) |
| --- | ---: | ---: |
| 1K independent contacts | 0.718 / 0.896 / 1.067 | 0.698 / 0.922 / 1.610 |
| 10K independent contacts | 5.389 / 6.483 / 6.870 | 4.905 / 5.726 / 6.014 |

The equivalent 10K CPU Dy medians are 8.247 ms and 8.109 ms; both
retain GPU SAP and PCM. GPU Dy with host admission measures 6.137 ms
and 6.140 ms. These are whole simulation steps, not kernel or
whole-process timings.

Evidence directories: `20261205T063344Z` (Release) and
`20261205T064029Z` (instrumented). The instrumented run retained all
successful run records and raw traces; its stage report is recoverable
with report-only summarization. Inactive GPU frames without numerical
admission are classified separately using completed-frame solver counts.

Independent-contact throughput and numerical correctness are established
for these workloads. Strongly connected star topologies remain expensive;
the 10K star records a first step rather than warmed throughput. The
fused Dy segment dominates its measured device execution. Sc collision
preparation and joins remain substantial in independent-contact scenes.
These findings guide subsequent optimization rather than changing the
qualified execution contract.

## Connected-contact comparison

The dense workload uses a confined simple cubic sphere assembly with
overlapping dynamic neighbors along all three axes, six static walls,
gravity, friction, zero restitution and deterministic initial velocities.
The same public authoring code runs on each executor. It uses a 1/120 s
step, eight position and two velocity iterations, and disables contact
notification callbacks.

| Scenario | Dynamic bodies | Initial neighboring pairs |
| --- | ---: | ---: |
| `hardware_dense_smoke` | 27 | 54 |
| `hardware_dense_1k` | 1,000 | 2,700 |
| `hardware_dense_10k` | 10,648 | 30,492 |
| `hardware_dense_100k` | 97,336 | 285,660 |

The small case runs in functional CI. Physical comparison excludes setup,
four warmup frames and diagnostic observations from completed-step timings.
The 1K case measures 48 frames; 10K and 100K measure 16. Quality observations
before simulation, after warmup and after the measurement window record
active bodies, maximum and RMS sphere penetration, wall penetration,
specific kinetic/potential energy, neighboring pairs and largest geometric
near-contact component. The latter uses a 0.04 m combined contact margin;
it is not a substitute for actual Sc touch or solver-row counters. A
nonfinite state, escaped body or insufficient active connected workload
rejects the run. These validity checks do not establish equivalent
convergence or a production error tolerance.

Build a Release CPU comparison configuration with the reference enabled
and profiling disabled, then use the same qualification harness:

```powershell
cmake -S . -B build-cpu-comparison -G Ninja `
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON `
  -DFYZZXYZZY_ENABLE_PHYSX_SOURCE=ON -DFYZZXYZZY_PROFILE_GPU=OFF
pwsh -NoProfile -File tools/hardware/qualify.ps1 -Backend Both `
  -Scenario hardware_dense_1k -Benchmark -Uninstrumented `
  -ReferenceBuild build-cpu-comparison -Samples 5 -WarmupRuns 2
```

Repeat for `hardware_dense_10k`. Select 100K explicitly when capacity
permits. The summary includes native and reference CPU results plus
hybrid CPU Dy, host-admitted GPU Dy and device-requested GPU Dy per
backend. Reference CPU uses the existing two-worker PABP/PGS configuration;
record SDK version and configuration with results. The comparison is a
fixed-budget baseline; compare convergence and quality before claiming
solver superiority. Reference timings do not establish its best possible
CPU configuration.

Run instrumented qualification separately without `-ReferenceBuild` or
`-Uninstrumented` to attribute stages. Dense traces distinguish requested
device admission from observed early admission. Retain the raw trace,
actual solver counts and physical-device profiler captures for dependency,
register, spill and occupancy analysis. No physical dense throughput
baseline is established yet.

## Acceptance and next measurements

A passing appliance establishes real-device execution of its covered
correctness scenarios, including the coupled numerical paths and switching.
Further performance qualification requires calibrated CPU/GPU overlap attribution,
full allocation/residency high-water measurements, descriptor/pipeline
churn accounting, 100K whole-scene throughput, and workload contact/constraint
counts beyond the rigid-body totals. Device heap live charges and root
reservations include interval high-water marks at allocation time. Committed category totals are sampled after deferred
block reclamation. Transfer staging allocation/reuse and fence-delayed buffer
reclamation are recorded separately; complete native allocation and physical
residency accounting remains outside these counters. The profiling build
includes main/worker CPU spans, important host joins and per-command GPU
segments, but the GPU clock is not calibrated to host time. Timestamp
queries alter execution cost; compare normal Release frame times separately
from instrumented runs. Compare GPU and CPU Dy on equivalent configurations
and solver quality before setting a crossover policy. In particular,
measure the PCM-to-Sc witness join against its actual CPU consumer rather
than assuming its removal improves the frame.

Do not merge a throughput regression on the basis of process-wall times
alone. Record the absolute frame budget and relative regression threshold
for each representative workload before accepting an optimization.
