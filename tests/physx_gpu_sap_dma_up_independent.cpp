// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

#include "physx_port/gpubroadphase/PxgSapSourceMembersNative.h"
#include "physx_port/gpubroadphase/PxgSapDmaUpFrameNative.h"
#include "physx_port/lowlevelaabb/include/BpBroadPhaseUpdate.h"
#include "physx_gpu/source_physx_root_callback.h"
#include "physx_gpu/source_physx_mapped_report_roots.h"

#include "extensions/PxDefaultAllocator.h"
#include "foundation/PxErrorCallback.h"
#include "foundation/PxFoundation.h"
#include "foundation/PxPhysicsVersion.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>

using namespace fyzz::compute;
using namespace fyzz::physx_gpu;

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct SourceErrors final : physx::PxErrorCallback {
    bool reported = false;
    void reportError(physx::PxErrorCode::Enum, const char* message,
                     const char*, int) override {
        reported = true;
        std::cerr << "PhysX SAP DMA-up: " << message << '\n';
    }
};

struct Foundation {
    physx::PxDefaultAllocator allocator;
    SourceErrors errors;
    physx::PxFoundation* instance = nullptr;
    Foundation() : instance(PxCreateFoundation(
        PX_PHYSICS_VERSION, allocator, errors)) {
        require(instance != nullptr, "Original PhysX Foundation initialization failed");
    }
    ~Foundation() { if (instance) instance->release(); }
};

void exercise(Context& context) {
    Foundation foundation;
    CudaDeviceAddressMap addresses;
    SourceSapDmaNative stream(context, addresses);
    SourcePhysxHeapRoots deviceRoots(context, addresses);
    SourcePhysxDeviceRootCallback deviceCallback(deviceRoots, &stream);
    SourcePhysxMappedReportRoots pinnedRoots(
        context, addresses, stream,
        SourcePhysxMappedReportRoots::Mode::ForceStaged);
    SourcePhysxMappedReportRoots mappedRoots(
        context, addresses, stream,
        SourcePhysxMappedReportRoots::Mode::ForceStaged);
    bool aborted = false;
    const auto abort = [](void* data) noexcept {
        *static_cast<bool*>(data) = true;
    };

    constexpr auto group = physx::PxsHeapStats::eBROADPHASE;
    {
        physx::PxgHeapMemoryAllocatorManager manager(
            65536u, deviceCallback, pinnedRoots, mappedRoots,
            abort, &aborted);
        auto allocators = physx::PxgCreateAllocatorDesc(manager);
        {
            PxgSapSourceMembersNative sap(allocators, 32u, 16u);
            constexpr std::array<physx::Bp::ShapeHandle, 1> created{0u};
            const std::array<physx::PxBounds3, 1> bounds{
                physx::PxBounds3::centerExtents(
                    physx::PxVec3(0.0f, 0.0f, 0.0f),
                    physx::PxVec3(1.0f, 2.0f, 3.0f))};
            const std::array<physx::Bp::FilterGroup::Enum, 1> groups{
                physx::Bp::getFilterGroup_Dynamics(0u, false)};
            constexpr std::array<physx::PxReal, 1> distances{0.125f};
            const physx::Bp::BpFilter filter(false, false);
            const physx::Bp::BroadPhaseUpdateData initial(
                created.data(), 1u, nullptr, 0u, nullptr, 0u,
                bounds.data(), groups.data(), distances.data(),
                1u, filter, true, true);

            // A rejected borrowed source array must not consume frame
            // ownership or queue any GPU uploads before the first update.
            const physx::Bp::BroadPhaseUpdateData invalid(
                created.data(), 1u, nullptr, 0u, nullptr, 0u,
                bounds.data(), groups.data(), nullptr,
                1u, filter, true, true);
            bool rejected = false;
            try {
                pre_broadphase_native(
                    invalid, sap.pre_broadphase_buffers(), stream);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            require(rejected && sap.num_boxes() == 0u &&
                    sap.force_update() &&
                    stream.submission_stats().upload_batches == 0u,
                    "Rejected SAP input mutated original source frame state");

            pre_broadphase_native(initial, sap.pre_broadphase_buffers(), stream);
            auto frame = begin_sap_update_native(
                initial, sap.dma_up_members(nullptr, mappedRoots),
                stream, sap.force_update());
            require(frame.execute_gpu_stages &&
                    frame.counts.previous_boxes == 0u &&
                    frame.counts.current_boxes == 1u &&
                    frame.counts.created == 1u &&
                    frame.counts.projections == 2u &&
                    sap.num_boxes() == 1u && sap.force_update(),
                    "Original SAP created-frame DMA admission changed");

            // Inspect the real original broadphase descriptor uploaded by
            // gpuDMAUp, not a synthetic host-side descriptor substitute.
            const auto descriptorGpu = sap.dma_up_members(nullptr, mappedRoots)
                .descriptor_gpu_buffers.broadphase.getDevicePtr();
            const auto descriptorView = addresses.resolve(
                descriptorGpu, sizeof(physx::PxgBroadPhaseDesc));
            physx::PxgBroadPhaseDesc uploaded{};
            const std::array<DownloadSpan,1> descriptorFetch{{
                {descriptorView.buffer,descriptorView.offset,
                 &uploaded,sizeof(uploaded)}
            }};
            stream.fetch(descriptorFetch);
            require(uploaded.numCreatedHandles == 1u &&
                    uploaded.numRemovedHandles == 0u &&
                    uploaded.numPreviousHandles == 0u &&
                    uploaded.max_found_lost_pairs == 32u &&
                    uploaded.max_found_lost_agg_pairs == 16u &&
                    uploaded.updateData_createdHandles != nullptr &&
                    uploaded.updateData_fpBounds != nullptr,
                    "Original SAP uploaded descriptor lost source fields");

            const auto createdGpu = reinterpret_cast<std::uintptr_t>(
                uploaded.updateData_createdHandles);
            const auto createdView = addresses.resolve(
                createdGpu, sizeof(physx::PxU32));
            physx::PxU32 observedHandle = ~physx::PxU32{0};
            const auto boundsGpu = reinterpret_cast<std::uintptr_t>(
                uploaded.updateData_fpBounds);
            const auto boundsView = addresses.resolve(
                boundsGpu, sizeof(physx::PxBounds3));
            physx::PxBounds3 observedBounds;
            const std::array<DownloadSpan,2> sourceFetch{{
                {createdView.buffer,createdView.offset,
                 &observedHandle,sizeof(observedHandle)},
                {boundsView.buffer,boundsView.offset,
                 &observedBounds,sizeof(observedBounds)}
            }};
            stream.fetch(sourceFetch);
            require(observedHandle == created.front(),
                    "Original SAP created handle was not uploaded on source stream");
            require(observedBounds.minimum.x == -1.0f &&
                    observedBounds.minimum.y == -2.0f &&
                    observedBounds.maximum.z == 3.0f,
                    "Original SAP bounds were not transferred by preBroadPhase");

            // GPU readback observes the preceding source upload, while
            // a later upload remains ordered after that publication.
            const auto probe=context.create_buffer(
                32u,MemoryPlacement::DeviceLocal);
            const auto probe_address=addresses.register_allocation(probe,32u);
            const std::array<std::uint32_t,8> expected_first{{
                11u,13u,17u,19u,23u,29u,31u,37u
            }};
            auto first_values=expected_first;
            const std::array<std::uint32_t,8> next_values{{
                41u,43u,47u,53u,59u,61u,67u,71u
            }};
            std::array<std::uint32_t,8> read_values{};
            const std::array<DownloadSpan,1> probe_readback{{
                {probe,0u,read_values.data(),sizeof(read_values)}
            }};
            stream.queue_uploads({
                {probe_address,first_values.data(),16u},
                {probe_address+16u,first_values.data()+4u,16u}
            });
            require(stream.commands().size()==1u &&
                    std::get<CopyCommand>(stream.commands().front()).bytes==
                        sizeof(first_values),
                    "Adjacent source uploads did not share one transfer");
            first_values.fill(0u);
            // Another group in the same submission must occupy a distinct
            // range of the same page, without replacing the first snapshot.
            stream.queue_uploads({{
                probe_address+16u,next_values.data()+4u,16u
            }});
            const auto& commands=stream.commands();
            require(commands.size()==2u &&
                    std::holds_alternative<CopyCommand>(commands[0]) &&
                    std::holds_alternative<CopyCommand>(commands[1]),
                    "Source uploads did not use native transfer copies");
            const auto first_copy=std::get<CopyCommand>(commands[0]);
            const auto second_copy=std::get<CopyCommand>(commands[1]);
            require(first_copy.source==second_copy.source &&
                    second_copy.source_offset>=first_copy.source_offset+first_copy.bytes,
                    "Source upload groups did not share disjoint page ranges");
            auto expected_snapshot=expected_first;
            std::copy(next_values.begin()+4u,next_values.end(),
                      expected_snapshot.begin()+4u);
            const auto fused_before=
                stream.submission_stats().fused_readbacks;
            const auto separate_before=
                stream.submission_stats().readback_submissions;
            stream.begin_fetch(probe_readback);
            require(stream.submission_stats().fused_readbacks==
                        fused_before+1u &&
                    stream.submission_stats().readback_submissions==
                        separate_before,
                    "Source upload/readback required separate native submissions");
            stream.queue_uploads({{
                probe_address,next_values.data(),sizeof(next_values)
            }});
            // A completed producer may release its upload page before
            // witness publication. The earlier snapshot must remain intact.
            stream.submit();
            stream.finish_fetch();
            require(read_values==expected_snapshot,
                    "Source readback lost its enqueue-time upload snapshot");
            stream.fetch(probe_readback);
            require(read_values==next_values,
                    "Source fetch failed to retain later ordered GPU work");
            stream.queue_uploads({{
                probe_address,expected_first.data(),sizeof(expected_first)
            }});
            const auto cancelled=std::get<CopyCommand>(stream.commands().front());
            require(cancelled.source==first_copy.source,
                    "Completed source upload page was not reused");
            stream.discard_unsubmitted_commands();
            stream.fetch(probe_readback);
            require(read_values==next_values,
                    "Discarded source upload reached the GPU");
            // Use an extent with no existing idle page. A separate ordered
            // GPU observation completes its upload without publishing the
            // source witness or consuming the source submission token.
            constexpr std::size_t large_bytes=1024u*1024u;
            const auto large=context.create_buffer(large_bytes,MemoryPlacement::DeviceLocal);
            const auto large_address=addresses.register_allocation(large,large_bytes);
            std::vector<std::uint32_t> large_input(large_bytes/4u,0x12345678u);
            std::uint32_t large_witness=0u;
            const std::array<DownloadSpan,1> large_readback{{
                {large,0u,&large_witness,sizeof(large_witness)}
            }};
            stream.queue_uploads({{large_address,large_input.data(),large_bytes}});
            const auto large_copy=std::get<CopyCommand>(stream.commands().front());
            stream.begin_fetch(large_readback);
            std::uint32_t observed_large=0u;
            context.download(large,0u,&observed_large,sizeof(observed_large));
            require(observed_large==0x12345678u && large_witness==0u &&
                    stream.has_pending_fetch(),
                    "Independent completion prematurely published the source witness");
            large_input.front()=0x87654321u;
            stream.queue_uploads({{large_address,large_input.data(),large_bytes}});
            require(std::get<CopyCommand>(stream.commands().front()).source==large_copy.source,
                    "Completed upload page was unavailable before witness publication");
            stream.submit();
            stream.finish_fetch();
            require(large_witness==0x12345678u,
                    "Reused upload page changed the earlier source witness");
            stream.wait_at_fetch();
            context.download(large,0u,&observed_large,sizeof(observed_large));
            require(observed_large==0x87654321u,
                    "Reused upload page lost its later source snapshot");
            require(addresses.unregister_allocation(large_address)==large,
                    "Large source probe allocation lost its owner");
            context.retire_buffer(large);
            read_values.fill(0u);
            stream.begin_fetch(probe_readback);
            stream.queue_uploads({{
                probe_address,expected_first.data(),sizeof(expected_first)
            }});
            stream.abandon_fetch();
            require(!stream.commands().empty() &&
                    stream.submitted_token_count()==1u &&
                    read_values==std::array<std::uint32_t,8>{},
                    "Abandoned source fetch did not retain its accepted token");
            stream.discard_unsubmitted_commands();
            stream.fetch(probe_readback);
            require(stream.submitted_token_count()==0u,
                    "Later source fetch did not retire cancelled readback");

            read_values.fill(0u);
            std::array<std::uint32_t,8> numerical{};
            const std::array<DownloadSpan,1> numerical_readback{{
                {probe,0u,numerical.data(),sizeof(numerical)}
            }};
            stream.begin_fetch(probe_readback);
            stream.begin_numerical_fetch(numerical_readback);
            stream.abandon_numerical_fetch();
            stream.abandon_fetch();
            require(stream.submitted_token_count()==2u,
                    "Cancelled witness and numerical tokens were not retained");
            require(stream.discard_and_wait() &&
                    stream.submitted_token_count()==0u &&
                    read_values==std::array<std::uint32_t,8>{} &&
                    numerical==std::array<std::uint32_t,8>{},
                    "Combined source cancellation published or lost a token");
            stream.fetch(probe_readback);
            require(read_values==next_values,
                    "Abandoned source fetch changed resident data");
            require(addresses.unregister_allocation(probe_address)==probe,
                    "Source probe allocation lost its owner");
            context.retire_buffer(probe);

            // Source update() runs gpuDMAUp even when only the forced
            // convergence pass is pending, then once more on an idle pass.
            const physx::Bp::BroadPhaseUpdateData quiet(
                nullptr, 0u, nullptr, 0u, nullptr, 0u,
                bounds.data(), groups.data(), distances.data(),
                1u, filter, false, false);
            for (unsigned step = 0; step != 2u; ++step) {
                pre_broadphase_native(
                    quiet, sap.pre_broadphase_buffers(), stream);
                const auto before = stream.submission_stats().upload_batches;
                frame = begin_sap_update_native(
                    quiet, sap.dma_up_members(nullptr, mappedRoots),
                    stream, sap.force_update());
                require(frame.counts.current_boxes == 1u &&
                        frame.counts.created == 0u &&
                        frame.counts.projections == 2u &&
                        frame.execute_gpu_stages == (step == 0u) &&
                        !sap.force_update() &&
                        stream.submission_stats().upload_batches > before,
                        "Original SAP quiet DMA/forced-update ordering changed");
                stream.wait_at_fetch();
                manager.flushDeferredDeallocs();
            }
            physx::PxgBroadPhaseDesc quietDescriptor{};
            const std::array<DownloadSpan,1> quietFetch{{
                {descriptorView.buffer,descriptorView.offset,
                 &quietDescriptor,sizeof(quietDescriptor)}
            }};
            stream.fetch(quietFetch);
            require(quietDescriptor.numCreatedHandles == 0u &&
                    quietDescriptor.numRemovedHandles == 0u &&
                    quietDescriptor.numPreviousHandles == 1u &&
                    quietDescriptor.max_found_lost_pairs == 32u &&
                    quietDescriptor.updateData_fpBounds ==
                        uploaded.updateData_fpBounds,
                    "Original SAP quiet DMA descriptor lost persistent history");
        }
        manager.flushDeferredDeallocs();
        require(manager.getDeviceHeapStats().stats[group] == 0u,
                "Original SAP DMA frame teardown left live source buddy blocks");
    }
    deviceRoots.close(&stream);
    require(deviceRoots.live_roots() == 0u &&
            pinnedRoots.live_roots() == 0u &&
            mappedRoots.live_roots() == 0u &&
            addresses.live_allocations() == 0u &&
            !aborted && !foundation.errors.reported,
            "Original SAP DMA-up leaked native resources or reported an error");
}
} // namespace

int main() {
    try {
        Context context(
#if defined(FYZZXYZZY_TEST_D3D12)
            Backend::D3D12
#else
            Backend::Vulkan
#endif
        );
        exercise(context);
        std::cout << "Original PhysX SAP DMA-up and update admission PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Original PhysX SAP DMA-up and update admission FAILED: "
                  << e.what() << '\n';
        return 1;
    }
}
