<!-- SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Execution architecture worklist

The target is a complete, independent CPU/Vulkan/D3D12 physics engine.
Execution follows numerical dependencies, not module boundaries. CPU
orchestration retains authored identities, filtering, callbacks and public
publication; dense numerical work remains on the device where beneficial.
Optimize end-to-end frame latency, throughput, memory traffic and numerical
quality rather than individual dispatch or barrier counts.

## Completed foundations

- [x] Establish ordered source execution, device numerical admission,
  resident actor/contact state and independent witness/result publication.
- [x] Reduce redundant numerical preparation, actor mirror traversal and
  friction-anchor packing.
- [x] Pack numerical inputs and source upload snapshots into native transfer
  storage; publish ordinal readback directly into its consumer.
- [x] Reuse readback, upload and frame-input storage according to recent
  demand; preserve live history when contracting numerical arenas.
- [x] Combine compatible transfer regions and retain unchanged native
  pipeline/descriptor bindings.
- [x] Track Vulkan byte-range hazards and producer visibility; detect
  conflicting D3D12 UAV reader/writer ranges.
- [x] Use one Vulkan device command recorder for copies and dispatches.
- [x] Use D3D12 buffer promotion and decay at submission boundaries,
  retaining intra-submission transition and UAV dependencies.
- [x] Skip unused LFS payloads during CI configuration.
- [x] Separate recorded and submitted resource lifetime, provisional PCM
  history relocation, nonblocking journal repair, and readback cancellation.
  Join rejected source tokens at one completion boundary and preserve
  immutable mapped inputs across replacement.
- [x] Retain descriptor and endpoint state across packed singleton PGS
  iterations; publish contact body deltas at descriptor boundaries.
  Keep the biased motion snapshot distinct from final velocity state.
- [x] Synchronize serial singleton partition runs only at cooperative
  motion capture and integration; retain dependencies between concurrent
  conflict partitions.
- [x] Retain single-row packed joint Jacobians, phase coefficients and
  accumulated impulse across the solve. Use the same row operation as
  streamed multi-row joints and publish the final impulse once.
- [x] Retain single-patch contact metadata across packed iterations and
  publish final friction anchors directly from solved tangent rows.
  Stream variable-size manifolds without per-lane row arrays.
- [x] Pack normal and tangent numerical rows to 56 and 52 bytes.
  Resolve the shared contact impulse limit from its preparation record
  once per descriptor span rather than duplicating it per normal row.
- [x] Stream serial singleton colors as contiguous descriptor runs.
  Preserve ordering and synchronize only at run boundaries, cooperative
  motion capture, and integration. All-singleton tasks require no
  per-iteration color-boundary loads.
- [x] Retain responding endpoints across consecutive serial descriptors
  by solver-body ordinal. Publish evicted endpoints and flush retained
  state at the run boundary; preserve per-descriptor inverse masses.
- [x] Execute each phase of single-color fused tasks under exclusive
  descriptor ownership. Retain numerical state within the phase and
  synchronize only for cooperative motion capture and integration.
- [x] Parallelize uncontended static endpoint reservations in large
  color tasks. Preserve encounter rank for repeated endpoints and emit
  single-color descriptors directly without histogram or atomic scatter.
- [x] Retain serial-run endpoint state across iteration boundaries in
  fully serial fused tasks. Flush at motion capture and integration
  rather than at each iteration; retain tiled run boundaries.
- [x] Relocate device-admitted contact windows during descriptor
  expansion using Sc's exact prefix. Share relocation between colored
  and packed tasks without capacity staging or a separate traversal.
- [x] Emit retained-color descriptors during expansion and preserve
  unchanged raw records. Keep packed descriptors local through
  preparation, solve, and integration.
- [x] Omit sorted descriptor, partition, raw descriptor, cursor and
  endpoint coloring storage for host-admitted packed-only frames.
  Keep source tokens and the authored descriptor table; mixed and
  device-admitted frames retain their required coloring capacity.
- [x] Place device-only coloring workspace beyond the input packet.
  Upload source tokens, authored descriptors and schedule inputs in
  one contiguous copy, without staging GPU-owned scratch.
- [x] Initialize only admitted color histogram entries. Include sorted
  descriptor and coloring workspace locations in retained schedule
  identity; validate the compact result extent independently of uploads.
- [x] Reuse partition slots for static reservation lists, histogram
  counts and scatter offsets. Atomic scatter leaves exact partition
  ends in place; reserve separate wide-color lists only for resident
  tiled scheduling.
- [x] Bound resident wide-color lists by cross-workgroup colors
  and derive list offsets from disjoint task descriptor ranges.
  Initialize endpoint priorities only at their consuming phases.
- [x] Preserve unchanged sorted descriptors and retained task mode and
  wide-color lists. Rebuild global tiles from locally retained or
  newly colored tasks without rescanning unchanged partitions.
- [x] Bound the shared resident partition tile pool by wide-color
  widths and intervening narrow runs, rather than response count.
- [x] Declare endpoint remapping and tiled numerical preparation
  accesses by their actual arena tables and source bindings, including
  friction history, contact extents and task error publication.
- [x] Declare coloring and tile construction access ranges separately
  from numerical solver rows. Preserve combined body initialization,
  resident schedule reuse, task errors and indirect argument writes.
- [x] Compose fused and packed dependencies from their numerical phases.
  Declare integration result streams and external shape and actor state
  explicitly; free flight excludes constraint rows and solver inertia.
- [x] Share Vulkan descriptor sets across dispatches with identical
  physical bindings. Preserve dispatch-local access tracking and push
  constants, and skip redundant native descriptor binds.
- [x] Normalize Vulkan operation aliases into exact disjoint access
  intervals before updating queue hazard history. Coalesce only
  adjacent intervals with identical scope and write intent.
- [x] Use Vulkan Synchronization2 with individual barrier stage and
  access scopes, exact copy and storage access masks, and 64-bit
  dependency history across submissions.
- [x] Use D3D12 enhanced buffer barriers and access epochs for compute,
  copy and indirect dispatch dependencies. Copy non-overlapping buffer
  regions directly, without relocation staging.

- [x] Reuse validated dispatch access ranges within each native batch.
  Normalize Vulkan aliases and group D3D12 buffer ranges once per
  matching descriptor/access declaration; retain per-operation hazards.

- [x] Resolve and validate physical views once per distinct native
  descriptor table. Retain dispatch-local shape and access validation;
  key D3D12 heap reuse by the actual unique table layout.

- [x] Resolve dependency ranges to dense batch resource ordinals.
  Avoid unchanged Vulkan interval mutations and D3D12 reader-range
  maintenance after an epoch admits its first writer.

- [x] Share frame-local Dy phase resource declarations between numerical
  launches. Keep per-launch parameters and indirect arguments independent,
  and retain source-root lifetime checks for shared declarations.

- [x] Retain prepared table and range identities for shared declarations.
  Alternating numerical phases and indirect chunks reuse their distinct
  plans without repeating physical table matching or range normalization.

- [x] Store Dy launch parameters in a contiguous frame-local word store.
  Launches retain immutable slices through recording, upload expansion
  and submission; validate their extents independently of access-plan reuse.

- [x] Pack independent one-descriptor compact islands into lane-owned
  fused tiles within resident mixed schedules. Retain the wide-task
  count independently of the compact tile count and preserve tile reuse.

- [x] Capture resident wide-task motion at the ordered numerical writers
  of the final biased iteration. Zero-initialized untouched endpoints
  retain their motion state; the separate motion traversal is unnecessary.

- [x] Retain exclusively owned single-row joint preparation through its
  packed solve. Materialize rows only when another numerical phase
  consumes them; retain the final accumulated impulse publication.

- [x] Resolve contact geometry identity and shared PCM normals once per
  preparation owner. Stream point and tangent rows with grouped coefficient
  loads; publish final impulses directly without rewriting dead scratch.

- [x] Keep full single-workgroup colors inside local numerical runs.
  Bound wide-stage iterations by candidate wide components rather than
  unrelated compact islands or independent component iteration maxima.

- [x] Retain nonempty resident stage ends in numerical order. Independent
  components advance through occupied stages without alternating empty
  local runs; the portable indirect command envelope stays bounded.

- [x] Prepare resident wide constraints within their first numerical
  tile visit. Retain preparation dependencies only on the first
  iteration and omit the standalone preparation dispatch and tile range.

- [x] Preserve biased motion at the numerical owner across both solver
  phases of initialized compact islands. Retain serial endpoints and
  exclusive row state across the position/velocity boundary; skip the
  cooperative snapshot traversal and its synchronization.

These are implementation milestones, not hardware-performance acceptance.

- [x] Omit solver-body storage entirely in host-admitted packed-only
  frames. Read inverse masses from resident actors and retain initial,
  biased and final deltas in the owning lane. Prepare body motion and
  inertia within the packed task when all solver rows are exclusively
  responding and covered by integration ordinals. Shared nonresponding
  inputs retain ordered preparation. Mixed and device-admitted schedules
  retain shared body storage.

- [x] Compile fused, host-packed, wide numerical and auxiliary Dy modes
  independently; instantiate only used pipelines.
- [x] Share retained and partitioned descriptor execution, packed body
  preparation and integration, and resident packed numerical entry.
- [x] Use prepared joint Jacobians for orthogonalization and a common
  row iteration for private and materialized joints.

- [x] Keep CPU-origin PCM history publication recorded until its first
  device consumer or collision-only commit. A host witness publication
  does not require a separate device submission.

- [x] Admit unique Sc candidate bodies before canonical sorting. Reuse
  validated source ordinals for edge remapping, joint preparation and
  numerical publication without repeating endpoint searches.

- [x] Accumulate resident wide-schedule bounds during candidate component
  validation. Retain compact width records only for potentially wide
  components; reduce those records rather than revisiting every actor.

- [x] Consume staged actor-local metadata and pose directly during Dy
  admission. Validate source-epoch ownership and inverse mass; prepare
  velocity, sleep, force modifications and interaction counts at their
  numerical dependency boundary. Early actor staging omits integration-only
  fields.

- [x] Construct integration records only at the selected numerical
  submission. Pre-witness execution packs its admitted candidate range;
  joined execution packs only accurate active and free-flight sources.
  Inactive candidate slots remain empty without a separate clearing pass.

- [x] Resolve active Gu and joint source streams during solver-body
  admission. Partition tasks consume the existing indexed ranges and
  island counts instead of traversing the intrusive edge chains again;
  preserve per-task joint ordering.

- [x] Prepare admitted solver-body rows while classifying accurate
  island tasks. Emit responding-task counts and potential wide-task
  bounds with each task; only wide late-admission candidates require
  a separate exact response check.

- [x] Resolve active accurate-island node ranges through the owning
  island record. Rebuild the reverse index with the contiguous offsets;
  graph checkpoint and rollback retain both together.

- [x] Retain compact device task ranges after parallel root/range
  validation. Refresh iteration limits, partition bounds and numerical
  tokens in place; reuse canonical root indices without another union
  traversal.

- [x] Publish Sc task dispatch arguments directly to the shared physical
  indirect resource. Preserve the diagnostic header and zero both launch
  extents on numerical admission errors; no intermediate copy is required.

- [x] Reuse completed source upload pages before host witness
  publication. Query completion only when another page would be allocated;
  retain the original submission and readback ownership until their joins.

- [x] Observe native queue completion when an otherwise busy allocation
  is considered for reuse. A completed prefix releases retired buffers
  and permits mapped-input reuse without retiring submission tokens or
  publishing readbacks. Both backends retain their device dependencies.

- [x] Age Dy numerical arena, input, result and indirect partition
  storage during committed idle frames. Contract partition arguments
  under sustained lower demand; replacement invalidates retained launch
  schedules. Actor-local, joint and friction histories retain their own
  lifetimes.

- [x] Use compact touch-only journaling for host-origin PCM epochs.
  Publish the eight-byte snapshot with the completed host witness;
  allocate and upload candidate descriptors only for GPU PCM epochs.
  Mixed epochs retain their full numerical cache journal.

- [x] Separate retained Dy task-color validation from shared tile-pool
  reuse. A changed task invalidates the shared tile pool without
  invalidating independent tasks' prior-count proof.

- [x] Share compact and parallel retained connectivity validation.
  A changed isolated response flag invalidates numerical membership
  without rebuilding canonical roots. Compact admission needs no retained
  responding-node bitmap or post-wake publication of that bitmap.

- [x] Close recorded source uploads at the commit of a frame without
  a numerical consumer. Release epoch-local joint staging markers;
  preserve rollback ownership until the final source join.
- [x] Retire submitted source commands at commit when no later consumer
  joins them, including discarded early admission and idle history repair.
- [x] Include fused and standalone readback copies in native D3D12 GPU
  timestamp traces; check operation identity and extent on both backends.
- [x] Return deferred buddy blocks to the scene heap at completed frame
  commit; verify idle arena contraction releases the actual solver charge.
- [x] Reclaim deferred blocks after a drained rollback; reject further
  scene commits if heap reclamation fails.
- [x] Validate pending witness publication before consuming Dy commit state;
  repeated rejected commits do not age numerical storage.

- [x] Admit resident actor metadata by its owning Dy validity state.
  Authored dynamics and motion-class changes invalidate only affected
  actors. Pose and sleep publication retain their own dependencies.
- [x] Retain canonical joint source order across unchanged membership.
  Ascending staged inputs and descending numerical rows share the same
  source index; early admission resolves their mapping directly.

- [x] Retain validated device island candidate edges independently of
  per-frame node flags. Unchanged edge records reuse their device input
  and degree analysis; response edits and retired storage republish it.

- [x] Retain canonical Sc candidate edges and actor ordinals across
  unchanged membership and awake admission. Refresh kinematic activity
  on incident edges and node iteration/activity words independently.
  Committed source revisions authorize reuse without a producer-side
  graph snapshot or comparison.

- [x] Retain canonical candidate ordinals during wake projection when
  every required member is already admitted. Validate dormant
  unprojected endpoints against fresh device touch sources.
- [x] Publish sparse PCM preparation indices in source order, clearing
  only absent slots. Reuse unchanged combined coefficients and timestep
  fields in the paired numerical preparation records.

- [x] Bound deferred PCM witness DMA runs by the last emitted contact
  rather than the maximum record extent. Resolve the dense source view
  once and collect selective normal reads with header runs.
- [x] Share mass-frame transforms across retained friction patch
  correlation within a contact manager.

- [x] Reuse Sc actor-stage and integration records without resetting
  active numerical inputs or resident metadata. Initialize inactive and
  kinematic slots separately; mixed inertia uploads consume only authored
  matrices and canonical zero records for device-owned rows.

- [x] Merge adjacent and overlapping readback source ranges on both
  backends. Preserve caller publication order and exclude unrequested
  gaps from staging capacity and native copies.

- [x] Retain generated world inertia in exclusive packed numerical lanes
  through normal, friction, joint preparation and integration. Omit the
  shared matrix arena for entirely lane-owned preparation. Cooperative
  device-generated inertia stores six independent components per body;
  authored-inertia schedules retain full matrices.

- [x] Retain exclusive lane unconstrained velocities until final actor
  publication. All-local tangent rows use a zero-capacity map header
  without per-anchor physical row addresses.

- [x] Keep free-flight unconstrained velocity private through integration,
  retain six independent components of generated lane inertia, and defer
  friction address-map materialization until a noncontiguous local range
  or shared numerical row requires it.

- [x] Retain up to four PCM normal rows and four tangent rows in exclusive
  single-patch numerical lanes. One patch normal and tangent basis serve
  the compact row coefficients and independent impulse vectors. Device
  contact prefixes omit lane-owned rows; source force windows remain intact.

- [x] Select one-point packed programs from contact source bounds and
  single-patch programs for mixed task sets. Cooperative independent
  execution retains one normal and at most two private tangent rows.

- [x] Point programs use a single normal preparation and solve operation.
  Only accumulated impulses are mutable across contact solver iterations;
  row coefficients remain read-only. Record point and mixed single-patch
  dispatch counts alongside pipeline construction timings.

- [x] Independent contact and joint programs own disjoint responding
  endpoints. Preparation snapshots host-initialized body deltas; numerical
  writers capture their biased motion directly. Point programs require
  private normal and tangent rows and omit shared row operations.

- [x] Bound joint projection history to preceding rows and retain only
  mutable joint impulses across solver iterations. Capture optional DXIL
  disassembly with physical-device qualification evidence.

- [x] Retain finite PCM request routing and native ElementSim descriptors
  under stable Sc identity and SAP handle projection. Refresh reset flags
  independently; build contiguous GPU-only witness reads directly.

- [x] Reconcile active island membership during the owning node sweep.
  Stage the accurate active actor prefix once during SAP overlap.

- [x] Use complete awake-actor staging to authorize retained graph
  admission without a separate candidate-node scan. Index submitted
  free-flight rows through the existing actor ordinal table. Rotate
  prior partition ends into the step checkpoint without copying.

- [x] Snapshot only the structurally modified IslandSim owner. Restore
  active reverse indices from the prior publication on rejection. Rotate
  consumed sleep readiness and deactivation streams without copying;
  reconcile only accurate activity after rigid sleep.

- [x] Drain source commands at commit only when work remains unjoined.
  Retain history journals until the final source dependency completes.

- [x] Retain the active node and island lists until their first mutation.
  Preserve the published allocation on rejected steps. Record only
  displaced speculative island positions for sleep ordering.

- [x] Consume GPU force modifiers and capture motion undo in the same
  traversal. Retain only solver-row identity for already-submitted Dy
  bodies; omit redundant host mass-frame and velocity preparation.

- [x] Admit already-submitted Dy response participants through their
  actor generation and canonical device ordinal, without allocating
  host solver rows or enumerating a second candidate body inventory.

- [x] Deduplicate free-flight actors at source admission and preserve
  their device ordinals through task preparation. Use the completed
  Dy readback's integrated-body count without rescanning pose results.

- [x] Reconstruct GPU friction patches during task-owned force writeback.
  Skip threshold candidate traversal when no live actor requests reports.

- [x] Consume numerical result and device task spans through leased native
  readback mappings. Preserve independent witness publication and recycle
  staging only after the numerical consumer releases it.

- [x] Admit contact and joint participants within the accurate-island task
  traversal. Use the resulting edge-stream ends directly for task ranges;
  preserve canonical body, manager and per-task joint order.

- [x] Share the mass-frame transforms between retained Gu friction
  validation, patch normals, anchor growth and tangent preparation.
- [x] Schedule free integration over the active candidate prefix and
  explicit free suffix, excluding trailing nonintegrating solver rows.
  Device component admission resolves potentially free candidates.

- [x] Separate Sc solver ordinal admission from CPU numerical storage.
  Joined and pre-witness GPU Dy use actor admission state and resident
  numerical inputs without allocating or preparing CPU PGS body rows.
  CPU PGS retains its dense numerical rows and zero-response partitions.

- [x] Compact sufficiently sparse free-flight candidate prefixes using
  the active integration ordinals. Reuse the list at the result join;
  dense prefixes retain direct indexing and no ordinal upload.
- [x] Declare typed Sc root, count and response-stream access extents
  without alignment padding or unused response capacity.

- [x] Pack rigid lock flags with the bounded shape count in each 36-byte
  integration record. Resolve record offsets in place and copy the complete
  input stream into the mapped packet once.

- [x] Reuse authorized actor-local mass properties for late integration
  sources and bound numerical actor views to current source slots.
  Dynamic ranges remain writable; disjoint immovable ranges are read-only.

- [x] Reconcile resident joint inputs with one content comparison and
  restrict numerical joint views and body remap accesses to live extents.
  Constrained result writes exclude the independent free-body suffix.
- [x] Report integration record, candidate ordinal, actor and joint view
  extents in the existing frame trace.

## Execution and lifetime work

- [ ] Audit the frame critical path using existing profiling: producer,
  consumer, data residency, observation points, dispatch boundaries,
  intermediate materialization, and rollback/lifetime constraints.
  Preserve genuine overlap between CPU preparation and GPU work.
- [ ] Separate physical allocation, shader descriptor and declared access
  extents. Exclude alignment padding and identify phase-specific reads and
  writes within numerical arenas. Validate bounds before recording work;
  use no additional descriptors or copies solely to communicate hazards.
- [x] Retain Vulkan byte-range producer and reader scopes across
  submissions. Commit dependency history only after successful submission;
  publish written mappable ranges to the host without a device-wide
  memory barrier. Preserve fence retirement and deferred frees.
- [ ] Audit transient arena peaks, initialization, scratch reuse and
  placement. Keep persistent histories separate in lifetime from frame
  scratch where useful; avoid unnecessary CPU mirrors, staging, copies,
  and host/device transfers. Keep hot numerical data local.
  - Joined PCM contact preparation uses the exact normal-row extent.
    Resident admission sizes descriptor and color storage by potentially
    responding edges. Compact normal rows use a response-bounded extent
    independent of source force publication. Pre-witness numerical
    backing still includes unresolved potential responses. Host-packed
    single-point normals have no physical numerical row. Resident Sc
    prefixes omit exclusive single-point normals; candidate topology bounds
    their backing before submission. Unresolved potential dependencies
    retain conservative capacity without a host observation. Exclusive
    single-anchor tangents retain their Jacobians, coefficients and impulses
    locally; source anchor slots map to independently sized physical rows.
    Multi-anchor and coupled patches retain physical backing. Persistent
    EdgeIndex anchor history grows independently of transient numerical
    storage; transient growth and contraction preserve no history bytes.
- [ ] Audit shader work and binding granularity. Keep pair- or group-local
  intermediates in registers/shared memory where practical; reduce
  redundant dispatch, compaction, scan and publication work.
- [ ] Exploit persistent accurate connectivity and admission. Reuse
  component membership and ordering when responding topology is unchanged.
  Handle additions, edge removals, splits, activation and retirement
  exactly. Rebuild affected components without a duplicate graph owner.
- [ ] Improve wide-island execution: determine real per-body constraint
  dependencies, partition and iteration ordering, and cross-cluster
  communication. Preserve PGS semantics, position/velocity phases,
  convergence, friction, and stable publication. Do not rely on
  cross-workgroup spin-wait forward progress.
  - [x] Lower consecutive local colors into bounded endpoint-owned runs.
    Preserve color order; split at conflicting chain ownership. Static
    and kinematic endpoints do not couple chains.
  - [x] Use the serial descriptor solver for each chain and publish live
    deltas at eviction or ownership handoff. Retain biased motion
    independently of the final velocity state.
  - [x] Retain run boundaries and descriptor destinations in existing
    partition storage. Rebuild on changed responding endpoints.
  - [x] Prepare resident-wide rows in their first-iteration numerical
    lanes, including endpoint-owned local runs. No separate cooperative
    preparation traversal or preparation-to-solve barrier is required.
  - [x] Compare independent narrow chains and late chain merges against
    explicit conflict partitions, including alternating endpoint order,
    nonresponding endpoints, biased motion and joint impulses.
  - [ ] Qualify construction cost, retained schedules, mixed iteration
    budgets and lane utilization on physical hardware. Use the existing
    high-degree and resident mixed-scene workloads.
- [ ] Revisit broadphase-to-PCM overlap. Continue admitted persistent
  numerical work independently of host reconciliation where valid;
  preserve filtering, new/retired manager identity and touch semantics.
  Evaluate sparse CPU versus resident GPU work by total frame cost.
- [ ] Evaluate pair-local PCM/GJK/EPA fusion, worklist necessity and
  cooperative support searches for complex convex geometry. Software
  adapter validation is not a hardware scheduling baseline.
- [ ] Review rollback, retirement, allocation lifetime and publication
  across all changed paths. Remove obsolete branches and duplicated
  ownership; retain only production execution paths with a defined role.
- [ ] Tighten regression coverage around observable physics, dependency
  ordering, memory lifetime, mixed workloads and rejected transactions.
  Remove redundant low-signal tests; keep independent numerical checks.
- [ ] Review CI caching, repeated builds and tests, shader compilation,
  suite partitioning and runner reliability without reducing coverage.
- [ ] Complete final architectural and capability review before physical
  hardware qualification. Record remaining feature gaps separately from
  execution infrastructure.

## Execution architecture exit criteria

Before the physical-device baseline:

- [ ] Verify the production frame graph from SAP through PCM, Sc admission,
  Dy and integration, including host witnesses, indirect launches, retained
  topology and rollback. Resolve unnecessary producer/consumer boundaries
  and repeated scheduling traversals with a demonstrable dependency or
  ownership simplification.
- [ ] Verify resource lifetime and access extents in both backends, including
  pending submissions, lazy pipeline creation, scratch replacement and
  retained history. Establish pipeline ownership and reuse without sharing
  mutable scene state.
- [ ] Close correctness and ownership gaps in mixed compact/wide admission,
  joint-only islands, free integration and changing contact topology.
  Establish the physical-GPU workload inventory and evidence requirements.
- [ ] Complete a focused cleanup and full numerical CI pass. Record any
  remaining architecture limitations and feature gaps.

Physical-device measurements determine further kernel fusion, workgroup and
wave sizing, private row layout, unrolling, occupancy, memory placement,
capacity tuning and CPU/GPU crossover policy. Do not require speculative
shader tuning or physical performance acceptance before the first baseline.

## Initial physical-device baseline

The initial baseline uses the production Scene fixture and the procedure in
[Physical-GPU qualification](HARDWARE_QUALIFICATION.md). The independent
Release and instrumented configurations cover the same workload inventory.

- [x] Exercise ordered source submission, witness and numerical publication,
  rollback, compact/wide admission and changing topology in integration CI.
- [x] Exercise buffer range hazards, readback ownership, fence-delayed
  reclamation and heap allocation lifetime on both compute backends.
- [x] Instrument source queue waits, transfers, GPU command segments, retained
  scheduling, device heap peaks, descriptor churn and staging allocations.
- [ ] Pass the complete qualification harness on physical Vulkan and D3D12.
- [ ] Establish warmed Release frame distributions and numerical budgets.
- [ ] Attribute the measured bottlenecks before further scheduling changes.

The baseline does not close SDK capability coverage or final performance
acceptance. Full native allocation/residency accounting, calibrated CPU/GPU
overlap, larger-scale throughput and workload-specific shader tuning remain
measurement work. The execution and lifetime work above remains open where
physical evidence or additional implementation is required.

## Qualification

Measure physical Vulkan and D3D12 GPUs across sparse/free bodies, compact
independent islands, large connected and mixed islands, persistent versus
changing contacts, and convex workloads. Record complete frame latency,
CPU preparation, device dispatch timing, queue occupancy, synchronization,
transfer and memory working set, solver convergence and numerical outcomes.
Use the same scene and configuration for comparisons. Software execution
qualifies API and numerical behavior, not physical GPU performance.

No optimization is accepted on dispatch count alone. A stage boundary
requires a real numerical dependency, device-wide coordination, host
observation or resource lifetime constraint. Maintain one authoritative
scene and numerical state; do not add a general-purpose graph runtime or
a shadow solver.
