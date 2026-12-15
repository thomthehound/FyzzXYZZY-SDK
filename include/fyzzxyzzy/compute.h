// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
#include <variant>
#include <utility>

namespace fyzz::compute {

// Backend-independent host API; the initial D3D12 backend is built as a
// separate implementation of Context until shared runtime selection lands.
enum class Backend { Vulkan, D3D12 };

// Auto preserves each backend's established default (Vulkan currently selects
// HostVisible; D3D12 selects DeviceLocal). HostVisible is an explicit, strict
// request for CPU-mappable, GPU-writeable storage: unsupported adapters
// reject it, never silently allocate a DEFAULT heap and label it mapped.
// DeviceLocal retains normal GPU-preferred storage with staging transfers.
// SharedLocal requires a GPU-local, CPU-mappable resource with explicit host
// visibility; it never selects nonlocal host memory.
// Upload is CPU-write-mapped, GPU-copy-source-only transfer storage.
enum class MemoryPlacement { Auto, HostVisible, DeviceLocal, SharedLocal, Upload };

// Only this explicit exception permits a higher-level source allocator to
// fall back from direct mapped storage to staging. Allocation exhaustion,
// lost devices and other failures must propagate, not silently downgrade.
class UnsupportedMemoryPlacement final : public std::runtime_error {
public:
    explicit UnsupportedMemoryPlacement(const char* reason)
        : std::runtime_error(reason) {}
};
// Map intent avoids claiming every read-only PhysX report was CPU-written.
enum class HostMapAccess { Read, Write, ReadWrite };

struct DeviceInfo {
    std::uint32_t ordinal = 0;
    std::string name;
    std::uint32_t vendor_id = 0;
    std::uint32_t device_id = 0;
    // Software adapters execute compute through the API but do not
    // determine the native hardware dispatch strategy.
    bool software_adapter = false;
    std::uint32_t api_version = 0;
    std::uint64_t max_storage_buffer_range = 0;
    // Device-creation-time descriptor binding alignment. Vulkan obtains its
    // physical-device limit; D3D12 structured 32-bit buffer views use 4.
    // Used to lower CUDA-style interior pointers without staging copies.
    std::uint64_t storage_buffer_offset_alignment = 4;
    std::uint32_t max_workgroup_invocations = 0;
    std::uint32_t max_workgroup_count[3] = {};
    std::uint32_t max_workgroup_size[3] = {};
    // Native subgroup/wave integer scan capability (compute stage).
    // Vulkan queries VK_SUBGROUP_FEATURE_ARITHMETIC_BIT; D3D12 queries
    // WaveOps and shader model via CheckFeatureSupport. Not a vendor ID.
    bool supports_wave_arithmetic = false;
    // Physical GPU-writable buffer memory that can also be CPU-mapped.
    // D3D12: device architecture + custom-heap support, not mere upload/
    // readback heaps. Vulkan: available host-visible/coherent memory type.
    bool supports_gpu_writable_host_visible = false;
    // A Vulkan DEVICE_LOCAL|HOST_VISIBLE memory type is possible even on
    // non-UMA systems (e.g. CPU-accessible discrete GPU memory). Do not
    // infer unified CPU/GPU architecture from this memory-type property.
    bool has_device_local_host_visible_memory = false;
    // A GPU-storage resource supports explicit SharedLocal placement for
    // compact CPU-authored inputs with no device transfer copy.
    bool supports_shared_frame_input = false;
    // These describe architecture-level UMA/cache guarantees where actually
    // exposed (D3D12 architecture query), not Vulkan HOST_COHERENT.
    bool unified_memory = false;
    bool cache_coherent_unified_memory = false;
    // Resolved during adapter admission / logical-device creation, never dispatch.
    bool supports_int64_shader = false;
    // Native Dy 1D's source impulse recurrence requires FP64 arithmetic.
    bool supports_float64_shader = false;
    bool supports_int64_wave = false; // 64-bit subgroup add/prefix is enabled.
    std::uint32_t subgroup_size = 0;
    std::uint32_t min_subgroup_size = 0;
    std::uint32_t max_subgroup_size = 0;
    // Vulkan: enabled subgroupSizeControl and compute-stage required-size support.
    // D3D12: SM6.6 WaveOps with an advertised selectable wave range.
    bool supports_required_subgroup_size = false;
    std::uint32_t shader_model = 0; // D3D_SHADER_MODEL enum value, 0 on Vulkan.
};

// The opaque identifier belongs to one Context. Zero is never a valid buffer.
using BufferId = std::uint64_t;

// Resource identifiers are owned by a Context and are never interchangeable.
using PipelineId = std::uint64_t;

// Zero is never a valid submission. A completed submission remains queryable
// until wait_submission() releases its tracking resources.
using SubmissionId = std::uint64_t;

enum class ShaderFormat { Spirv, Dxil };

struct ShaderBinary {
    ShaderFormat format = ShaderFormat::Spirv;
    std::vector<std::uint8_t> bytes;
    std::string entry_point = "main";
};

// The shader's declared view ABI is independent of whether several
// bindings refer to allocations in the same native resource. Raw means
// ByteAddressBuffer/RWByteAddressBuffer; Structured32 means 32-bit
// structured elements. Read bindings use t-registers on D3D12, writable
// bindings use u-registers. Indices within each register class are assigned
// in declaration order; Vulkan uses ordinary storage-buffer bindings.
enum class StorageBufferViewKind {
    RawRead,
    RawReadWrite,
    Structured32Read,
    Structured32ReadWrite
};

// Logical bindings use slots [0, count). Explicit storage views define
// the shader ABI and native descriptor types without inferring it from the
// number of buffers. Empty views retain the existing one-buffer arena and
// four-buffer AABB layouts while their callers migrate.
struct ComputePipelineDesc {
    ShaderBinary shader;
    std::uint32_t storage_buffer_binding_count = 0;
    std::uint32_t push_constant_bytes = 0;
    std::vector<StorageBufferViewKind> storage_buffer_views;
    // Zero leaves the wave width implementation-selected. A nonzero value
    // requires that physical width, not a logical-warp emulation.
    // D3D12 shaders must also encode the same [WaveSize] in their DXIL.
    std::uint32_t required_subgroup_size = 0;
};

// Source-derived *access intent*, not a request to change shader bindings.
// Unspecified preserves legacy conservative read/write hazard tracking.
// Accurate intent enables a backend to avoid ordering independent readers.
// A lying Read declaration can create a GPU data race; eventually cross-check
// these declarations against shader reflection/source manifests.
enum class BufferAccess { Unspecified, Read, Write, ReadWrite };

// A contiguous accessed interval relative to the descriptor base.
// Absence means the entire descriptor extent participates in dependencies.
struct BufferAccessExtent {
    std::size_t offset=0u;
    std::size_t bytes=0u;
};

struct BufferBinding {
    std::uint32_t slot = 0;
    BufferId buffer = 0;
    std::size_t offset = 0;
    std::size_t bytes = 0;
    BufferAccess access = BufferAccess::Unspecified;
    std::optional<BufferAccessExtent> access_extent;

    BufferAccessExtent accessed_extent() const noexcept {
        return access_extent.value_or(BufferAccessExtent{0u,bytes});
    }
};

struct DispatchSize {
    std::uint32_t x = 1;
    std::uint32_t y = 1;
    std::uint32_t z = 1;
};

// Commands own their parameter bytes through submission. Both implementations
// record ordered copies/dispatches with explicit GPU resource dependencies.
// A source-backed host-to-device transfer. Source memory is read and copied
// into Context-owned staging before submit_upload_batch returns; it may be
// immediately modified or freed. Multiple spans execute in given order.
struct UploadSpan {
    BufferId destination = 0;
    std::size_t destination_offset = 0;
    const void* data = nullptr;
    std::size_t bytes = 0;
};

// Multiple GPU-to-host outputs share one native readback resource and
// completion fence. Each destination receives only its requested bytes.
struct DownloadSpan {
    BufferId source = 0;
    std::size_t source_offset = 0;
    void* data = nullptr;
    std::size_t bytes = 0;
    bool mapped_view = false;
    // Readable bytes immediately before this span, available for coalescing.
    // Padding is never published to a destination.
    std::size_t source_merge_prefix = 0;
};

struct CopyCommand {
    BufferId source = 0;
    std::size_t source_offset = 0;
    BufferId destination = 0;
    std::size_t destination_offset = 0;
    std::size_t bytes = 0;
};

struct DispatchIndirectArgs {
    BufferId buffer = 0;
    std::size_t offset = 0; // Three GPU-written uint32 workgroup counts.
};

// Owned host snapshot for an ordered GPU upload inside a command batch.
// The backend packs snapshots into fence-owned transfer staging.
struct UploadCommand {
    BufferId destination = 0;
    std::size_t destination_offset = 0;
    std::vector<std::uint8_t> bytes;
};

// A phase can declare disjoint intervals of its existing descriptor slots.
struct DispatchAccess {
    std::uint32_t slot=0u;
    BufferAccessExtent extent;
    BufferAccess access=BufferAccess::ReadWrite;
};

// Immutable shader resource declarations can be shared by ordered launches.
struct DispatchResources {
    std::vector<BufferBinding> buffers;
    std::vector<DispatchAccess> accesses;
};

// Appending parameters cannot alter the words owned by earlier launches.
class DispatchParameterStorage {
    friend struct DispatchCommand;
    std::vector<std::uint32_t> words_;

    std::size_t append(std::span<const std::uint32_t> words) {
        const auto first=words_.size();
        words_.insert(words_.end(),words.begin(),words.end());
        return first;
    }
    std::span<const std::byte> bytes(std::size_t first,std::size_t count) const {
        if(first>words_.size() || count>words_.size()-first)
            throw std::invalid_argument("Dispatch parameter slice exceeds storage");
        return std::as_bytes(std::span<const std::uint32_t>(words_).subspan(first,count));
    }
public:
    DispatchParameterStorage()=default;
    DispatchParameterStorage(const DispatchParameterStorage&)=delete;
    DispatchParameterStorage& operator=(const DispatchParameterStorage&)=delete;
};

struct DispatchParameterSlice {
    std::shared_ptr<const DispatchParameterStorage> storage;
    std::size_t first=0u,count=0u;
};

struct DispatchCommand {
    PipelineId pipeline = 0;
    DispatchSize groups;
    std::vector<BufferBinding> buffers;
    std::vector<std::uint8_t> push_constants;
    // GPU-generated dimensions replace direct groups; leave groups {1,1,1}.
    std::optional<DispatchIndirectArgs> indirect;
    // Nonempty declares every shader access for this dispatch.
    std::vector<DispatchAccess> accesses{};
    // Shared declarations replace, rather than supplement, the owned vectors.
    std::shared_ptr<const DispatchResources> resources{};
    DispatchParameterSlice parameter_slice{};

    void append_parameters(const std::shared_ptr<DispatchParameterStorage>& storage,
                           std::span<const std::uint32_t> words) {
        if(!storage || !push_constants.empty())
            throw std::invalid_argument("Invalid shared dispatch parameter ownership");
        const auto first=storage->append(words);
        parameter_slice={storage,first,words.size()};
    }
    std::span<const std::byte> parameter_bytes() const {
        if(parameter_slice.storage) {
            if(!push_constants.empty())
                throw std::invalid_argument("Dispatch mixes owned and shared parameter bytes");
            return parameter_slice.storage->bytes(parameter_slice.first,parameter_slice.count);
        }
        if(parameter_slice.first || parameter_slice.count)
            throw std::invalid_argument("Dispatch parameter slice has no storage");
        return std::as_bytes(std::span<const std::uint8_t>(push_constants));
    }

    std::span<const BufferBinding> bindings() const noexcept {
        return resources?std::span<const BufferBinding>(resources->buffers):
                         std::span<const BufferBinding>(buffers);
    }
    std::span<const DispatchAccess> phase_accesses() const noexcept {
        return resources?std::span<const DispatchAccess>(resources->accesses):
                         std::span<const DispatchAccess>(accesses);
    }
    void validate_resource_ownership() const {
        if(resources && (!buffers.empty() || !accesses.empty()))
            throw std::invalid_argument("Dispatch mixes owned and shared resource declarations");
    }
    void share_resources() {
        validate_resource_ownership();
        if(resources)return;
        auto declaration=std::make_shared<const DispatchResources>(
            DispatchResources{std::move(buffers),std::move(accesses)});
        buffers.clear();
        accesses.clear();
        resources=std::move(declaration);
    }

    template<class Visit>
    void for_each_access(Visit visit) const {
        validate_resource_ownership();
        const auto views=bindings();
        const auto declared=phase_accesses();
        if(declared.empty()) {
            for(const auto& binding:views)
                visit(binding,binding.accessed_extent(),binding.access);
            return;
        }
        for(const auto& item:declared) {
            const BufferBinding* binding=nullptr;
            for(const auto& candidate:views)
                if(candidate.slot==item.slot) {
                    binding=&candidate;
                    break;
                }
            if(!binding)
                throw std::invalid_argument("Dispatch access has no descriptor");
            const auto extent=binding->accessed_extent();
            if(!item.extent.bytes || item.extent.offset<extent.offset ||
               item.extent.offset-extent.offset>extent.bytes ||
               item.extent.bytes>extent.bytes-(item.extent.offset-extent.offset))
                throw std::invalid_argument("Dispatch access exceeds binding extent");
            if((item.access!=BufferAccess::Read &&
                item.access!=BufferAccess::Write &&
                item.access!=BufferAccess::ReadWrite) ||
               (binding->access==BufferAccess::Read && item.access!=BufferAccess::Read) ||
               (binding->access==BufferAccess::Write && item.access!=BufferAccess::Write))
                throw std::invalid_argument("Dispatch access contradicts binding intent");
            visit(*binding,item.extent,item.access);
        }
    }
};

using BatchCommand = std::variant<CopyCommand, UploadCommand, DispatchCommand>;

std::vector<DeviceInfo> enumerate_devices(Backend backend);

class Context final {
    struct Impl;
public:
    // Owns completed staging until all requested mapped views are consumed.
    // The originating Context implementation must outlive the lease.
    class ReadbackLease final {
    public:
        ReadbackLease(const ReadbackLease&)=delete;
        ReadbackLease& operator=(const ReadbackLease&)=delete;
        ReadbackLease(ReadbackLease&& other) noexcept
            :impl_(std::exchange(other.impl_,nullptr)),id_(other.id_) {}
        ~ReadbackLease();
        std::span<const std::uint8_t> view(std::size_t index) const;
    private:
        friend class Context;
        ReadbackLease(Impl* impl,SubmissionId id) noexcept :impl_(impl),id_(id) {}
        Impl* impl_;
        SubmissionId id_;
    };

    explicit Context(Backend backend, std::uint32_t device_ordinal = 0);
    ~Context();

    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    Context(Context&&) noexcept;
    Context& operator=(Context&&) noexcept;

    const DeviceInfo& device_info() const;

    // Auto retains the pre-existing backend default. HostVisible requires
    // GPU-writable CPU mapping. SharedLocal additionally requires physical
    // GPU-local memory, so compact shared inputs cannot silently use slower
    // CPU-only storage.
    BufferId create_buffer(std::size_t bytes,
                           MemoryPlacement placement = MemoryPlacement::Auto);
    void destroy_buffer(BufferId id);

    // Invalidates the handle immediately without waiting for the GPU.
    // Its physical allocation remains alive at least until all submitted
    // GPU uses of the allocation have completed. No future
    // command may use id; this is a precursor to PhysX's deferred free on
    // async grow/copy. Pending submissions must still be waited or retired
    // through their normal API. The Context owns the retired allocation.
    void retire_buffer(BufferId id);

    // Direct CPU access to HostVisible, SharedLocal or Upload storage;
    // never implicitly synchronize. Upload requires Write access and
    // cannot be a GPU destination or shader binding. Callers must wait the existing source GPU
    // fence BEFORE reading GPU writes; finish CPU accesses before GPU uses
    // the resource. map_buffer returns a pointer valid until unmap_buffer.
    // Unmap makes CPU writes visible per backend memory-coherency rules.
    // Neither API stages a transfer or takes ownership of the buffer.
    // Mapping twice or freeing/retiring a mapped buffer is invalid.
    bool buffer_is_host_visible(BufferId id) const;
    // Nonblocking reference check. Polls completion only if the cached
    // completed queue prefix does not already cover the last reference.
    bool buffer_in_use(BufferId id) const;
    void* map_buffer(BufferId id,
                     HostMapAccess access = HostMapAccess::ReadWrite);
    void unmap_buffer(BufferId id);

    void upload(BufferId id, std::size_t offset, const void* data, std::size_t bytes);

    // Copies source bytes to Context-owned staging before returning, then
    // queues transfer to the device without waiting. Caller can immediately
    // reuse/free data; staging is retained until its submission completes.
    // The returned submission token participates in ordinary wait/retire.
    // Initial implementation requires nonempty, 4-byte-aligned transfers.
    SubmissionId submit_upload_buffer(BufferId destination, std::size_t offset,
                                      const void* data, std::size_t bytes);

    // Pack several copies into one Context-owned staging allocation and
    // submit them as one ordered GPU batch (one completion token). Entries
    // must be nonempty and 4-byte aligned; all sources are snapshotted.
    // Staging and its command resources survive until the token completes.
    SubmissionId submit_upload_batch(const std::vector<UploadSpan>& uploads);

    void download(BufferId id, std::size_t offset, void* data, std::size_t bytes) const;
    // Submit an ordered GPU readback into Context-owned staging without
    // blocking the caller. Pending readbacks own separate staging and can
    // finish or be cancelled independently by submission ID. Destination
    // pointers remain borrowed until finish_download_batch; false retires
    // the transfer without publishing rejected scene results.
    SubmissionId submit_download_batch(std::span<const DownloadSpan> downloads);
    // Append a readback tail to the producer's native submission.
    // The backend borrows the command vector as recording scratch and
    // restores its original contents before returning. The returned
    // token owns completion until finish_download_batch publishes results.
    SubmissionId submit_batch_with_readback(
        std::vector<BatchCommand>& commands,
        std::span<const DownloadSpan> downloads);
    void finish_download_batch(SubmissionId id, bool publish = true);
    // Mapped spans require mapped_view=true and a null destination. The
    // join publishes ordinary destinations in caller order and retains
    // staging for read-only views indexed by the original span order.
    // A leased batch cannot be finished or cancelled again.
    [[nodiscard]] ReadbackLease acquire_download_batch(SubmissionId id);
    // Detach borrowed destinations without waiting. Returns true if the
    // submission token still needs retirement by the caller.
    bool cancel_download_batch(SubmissionId id);
    // Synchronous wrapper for callers with an immediate host dependency.
    void download_batch(std::span<const DownloadSpan> downloads) const;

    // Submits a GPU transfer and completes it before returning.
    // Operations on a Context are synchronous and not thread-safe yet.
    void copy_buffer(BufferId source, std::size_t source_offset,
                     BufferId destination, std::size_t destination_offset,
                     std::size_t bytes);

    // Record and submit work without blocking the calling thread.
    // Work is ordered on this Context's compute queue.
    SubmissionId submit_copy_buffer(BufferId source, std::size_t source_offset,
                                    BufferId destination, std::size_t destination_offset,
                                    std::size_t bytes);

    PipelineId create_compute_pipeline(const ComputePipelineDesc& description);
#if defined(FYZZXYZZY_PROFILE_GPU)
    void set_pipeline_profile_label(PipelineId id,const char* label) const noexcept;
#endif
    void destroy_compute_pipeline(PipelineId id);
    void dispatch(PipelineId pipeline, DispatchSize groups,
                  const std::vector<BufferBinding>& buffers,
                  const void* push_constants = nullptr,
                  std::size_t push_constant_bytes = 0);

    SubmissionId submit_dispatch(PipelineId pipeline, DispatchSize groups,
                                 const std::vector<BufferBinding>& buffers,
                                 const void* push_constants = nullptr,
                                 std::size_t push_constant_bytes = 0);

    // Submit multiple operations in order using a single command buffer and
    // fence. Empty batches and invalid commands are rejected.
    SubmissionId submit_batch(const std::vector<BatchCommand>& commands);
    void execute_batch(const std::vector<BatchCommand>& commands);

    // Optional GPU timestamp span around a *single ordered batch*.
    // Returns nanoseconds on the device timeline, excluding CPU submission
    // and waiting. Includes in-batch copies and barriers, not isolated ALU
    // time. std::nullopt means this queue cannot timestamp compute work.
    // Blocks until the batch finishes; intended for profiling, not the
    // PhysX simulation critical path.
    std::optional<double> profile_batch_gpu_nanoseconds(
        const std::vector<BatchCommand>& commands);

    bool submission_complete(SubmissionId id) const;
    void wait_submission(SubmissionId id);
    // Ordered submissions on this Context queue retire after one fence
    // wait on the newest token. Each supplied token is released once.
    void wait_submissions(std::span<const SubmissionId> ordered);
    void wait_all();

private:
    std::unique_ptr<Impl> impl_;
};

} // namespace fyzz::compute
