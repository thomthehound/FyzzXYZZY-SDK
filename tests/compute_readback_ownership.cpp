// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

#include "fyzzxyzzy/compute.h"
#include "compute_staging_cache.h"
#include "compute_range_hazards.h"
#include "compute_readback_plan.h"
#if defined(FYZZXYZZY_PROFILE_GPU)
#include "hardware_profile.h"
#endif

#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace {

void verify_range_hazards() {
    using namespace fyzz::compute;
    constexpr RangeAccessScope upload{1ull<<32u,1u},shader_read{2u,1ull<<33u},
        shader_write{2u,1ull<<34u},download{1ull<<32u,8u},indirect{4u,16u};
    BufferRangeHazards hazards;
    struct Dependency {
        std::size_t begin,end;
        RangeAccessScope source,target;
        bool operator==(const Dependency&) const=default;
    };
    std::vector<Dependency> dependencies;
    const auto use=[&](std::size_t begin,std::size_t end,
                       RangeAccessScope scope,bool writes) {
        dependencies.clear();
        hazards.use(begin,end,scope,writes,
            [&](std::size_t a,std::size_t b,RangeAccessScope src,RangeAccessScope dst) {
                dependencies.push_back({a,b,src,dst});
            });
    };
    const auto expect=[&](std::initializer_list<Dependency> expected) {
        if(dependencies!=std::vector<Dependency>(expected))
            throw std::runtime_error("Incorrect byte-range dependency");
    };
    use(0u,64u,upload,true); expect({});
    use(128u,192u,upload,true); expect({});
    use(32u,96u,shader_read,false);
    expect({{32u,64u,upload,shader_read}});
    use(32u,96u,shader_read,false); expect({});
    use(48u,80u,download,false);
    expect({{48u,64u,upload,download}});
    use(48u,80u,indirect,false);
    expect({{48u,64u,upload,indirect}});
    use(48u,64u,shader_write,true);
    expect({{48u,64u,{(1ull<<32u)|6u,1u},shader_write}});
    use(32u,64u,download,false);
    expect({{32u,48u,upload,download},{48u,64u,shader_write,download}});
    use(64u,80u,upload,true);
    expect({{64u,80u,{(1ull<<32u)|6u,0u},upload}});
    use(0u,32u,download,false);
    expect({{0u,32u,upload,download}});
    use(128u,192u,shader_read,false);
    expect({{128u,192u,upload,shader_read}});
    // Stable subranges retain the producer and do not broaden dependencies.
    use(144u,160u,shader_read,false); expect({});
    use(144u,160u,download,false);
    expect({{144u,160u,upload,download}});
    use(0u,32u,shader_write,true);
    expect({{0u,32u,upload,shader_write}});
    for(unsigned i=0u;i<64u;++i) {
        use(8u,24u,shader_write,true);
        expect({{8u,24u,shader_write,shader_write}});
    }
    use(0u,32u,download,false);
    expect({{0u,32u,shader_write,download}});
    BufferRangeHazards contiguous;
    for(std::size_t i=0u;i<256u;++i)
        contiguous.use(i*4u,(i+1u)*4u,upload,true,
            [](auto,auto,auto,auto) {
                throw std::runtime_error("Disjoint writes synchronized");
            });
    dependencies.clear();
    contiguous.use(0u,1024u,download,false,
        [&](std::size_t a,std::size_t b,RangeAccessScope src,RangeAccessScope dst) {
            dependencies.push_back({a,b,src,dst});
        });
    expect({{0u,1024u,upload,download}});

    BufferRangeHazards host;
    const auto ignore=[](auto,auto,auto,auto) {};
    host.use(0u,64u,upload,true,ignore,true);
    host.use(16u,32u,shader_write,true,ignore,true);
    host.use(32u,48u,shader_read,false,ignore);
    host.use(128u,192u,upload,true,ignore);
    dependencies.clear();
    const auto publish=[&] {
        host.publish_host_writes([&](auto begin,auto end,auto writer) {
            dependencies.push_back({begin,end,writer,{}});
        });
    };
    publish();
    expect({{0u,16u,upload,{}},{16u,32u,shader_write,{}},
            {32u,48u,upload,{}},{48u,64u,upload,{}}});
    dependencies.clear();
    publish();
    expect({});
    host.use(48u,80u,shader_write,true,ignore,true);
    host.use(56u,64u,shader_write,true,ignore,true);
    publish();
    expect({{48u,80u,shader_write,{}}});
    dependencies.clear();
    host.use(56u,64u,shader_write,true,ignore,true);
    publish();
    expect({{56u,64u,shader_write,{}}});
}

void verify_fragmented_range_rewrite() {
    using namespace fyzz::compute;
    constexpr RangeAccessScope producer{2u,4u},witness{1u,8u},replacement{4u,16u};
    constexpr std::size_t records=32768u,stride=84u;
    const auto ignore=[](auto,auto,auto,auto) {};
    BufferRangeHazards hazards;
    hazards.use(0u,(records+2u)*stride,producer,true,ignore);
    for(std::size_t i=1u;i<=records;++i)
        hazards.use(i*stride+8u,i*stride+36u,witness,false,ignore);
    std::size_t cursor=stride,dependencies=0u;
    hazards.use(stride,(records+1u)*stride,replacement,true,
        [&](auto begin,auto end,auto source,auto target) {
            const bool read=(dependencies&1u)!=0u;
            const auto expected_end=read
                ?((dependencies+1u)/2u)*stride+36u
                :dependencies==2u*records
                    ?(records+1u)*stride
                    :(dependencies/2u+1u)*stride+8u;
            if(begin!=cursor || end!=expected_end || target!=replacement ||
               source!=RangeAccessScope{producer.stages|(read?witness.stages:0u),
                                        producer.access})
                throw std::runtime_error("Fragmented rewrite lost exact dependencies");
            cursor=end;
            ++dependencies;
        });
    if(dependencies!=2u*records+1u || cursor!=(records+1u)*stride)
        throw std::runtime_error("Fragmented rewrite omitted dependencies");
    dependencies=0u;
    hazards.use(0u,(records+2u)*stride,witness,false,
        [&](auto begin,auto end,auto source,auto target) {
            constexpr std::array<std::size_t,4> boundaries{
                0u,stride,(records+1u)*stride,(records+2u)*stride};
            if(dependencies>=3u || begin!=boundaries[dependencies] ||
               end!=boundaries[dependencies+1u] ||
               source!=(dependencies==1u?replacement:producer) || target!=witness)
                throw std::runtime_error("Fragmented rewrite failed to compact its producer");
            ++dependencies;
        });
    if(dependencies!=3u)
        throw std::runtime_error("Fragmented rewrite changed adjacent ranges");
}

void verify_operation_ranges() {
    using namespace fyzz::compute;
    constexpr RangeAccessScope read{2u,2u},write{2u,4u},both{2u,6u},
        upload{1u,1u},download{1u,8u};
    std::vector<OperationRangeUse> uses{
        {1u,32u,64u,write,true},
        {2u,0u,16u,write,true},
        {1u,0u,96u,read,false},
        {1u,48u,80u,write,true},
        {1u,100u,112u,read,false},
        {1u,112u,128u,read,false},
        {1u,40u,44u,read,false}};
    std::vector<OperationRangeUse> normalized;
    normalize_operation_ranges(uses,normalized);
    const std::vector<OperationRangeUse> expected{
        {1u,0u,32u,read,false},
        {1u,32u,80u,both,true},
        {1u,80u,96u,read,false},
        {1u,100u,128u,read,false},
        {2u,0u,16u,write,true}};
    if(normalized!=expected)
        throw std::runtime_error("Overlapping accesses lost exact byte-range intent");

    BufferRangeHazards hazards;
    hazards.use(0u,128u,upload,true,[](auto,auto,auto,auto) {});
    for(const auto& use:normalized)
        if(use.buffer==1u)
            hazards.use(use.begin,use.end,use.scope,use.writes,
                [](auto,auto,auto,auto) {});
    std::vector<OperationRangeUse> producers;
    hazards.use(0u,96u,download,false,
        [&](auto begin,auto end,auto source,auto) {
            producers.push_back({1u,begin,end,source,true});
        });
    if(producers!=std::vector<OperationRangeUse>{
        {1u,0u,32u,upload,true},
        {1u,32u,80u,both,true},
        {1u,80u,96u,upload,true}})
        throw std::runtime_error("Read-only aliases replaced the original producer");
}

void verify_dispatch_range_plans() {
    using namespace fyzz::compute;
    DispatchRangePlans plans;
    DispatchCommand first{};
    first.pipeline=1u;
    first.buffers={{0u,7u,0u,64u,BufferAccess::ReadWrite,{}}};
    first.accesses={{0u,{0u,16u},BufferAccess::Write}};
    auto repeat=first;
    repeat.groups.x=4u;
    repeat.push_constants={1u,2u,3u,4u};
    auto other=first;
    other.accesses[0].extent.offset=16u;
    auto reader=other;
    reader.accesses[0].access=BufferAccess::Read;
    auto indirect=reader;
    indirect.indirect=DispatchIndirectArgs{8u,0u};
    auto invalid=reader;
    invalid.accesses[0].extent.bytes=65u;
    std::size_t builds=0u,resolutions=0u;
    const auto prepare=[&](std::size_t table,const DispatchCommand& cmd) {
        const auto prepared=plans.prepare(cmd,[&] {
            ++resolutions;
            return table;
        },[&](std::size_t resolved,auto& ranges) {
            if(resolved!=table)
                throw std::runtime_error("Dispatch reused the wrong physical table");
            ++builds;
            cmd.for_each_access([&](const auto& binding,auto extent,auto access) {
                const auto begin=binding.offset+extent.offset;
                ranges.push_back({binding.buffer,begin,begin+extent.bytes,
                                  {2u,4u},access!=BufferAccess::Read});
            });
            if(cmd.indirect)
                ranges.push_back({cmd.indirect->buffer,cmd.indirect->offset,
                                  cmd.indirect->offset+12u,{4u,8u},false});
        });
        if(prepared.table!=table)
            throw std::runtime_error("Dispatch reused the wrong physical table");
        return prepared.range_plan;
    };
    const auto a=prepare(0u,first);
    const auto b=prepare(1u,other);
    if(prepare(0u,repeat)!=a || builds!=2u)
        throw std::runtime_error("Repeated dispatch rebuilt invariant access ranges");
    const auto c=prepare(1u,reader);
    const auto e=prepare(1u,indirect);
    if(b==c || c==e || plans.ranges(b)[0].begin!=16u ||
       !plans.ranges(b)[0].writes || plans.ranges(c)[0].writes ||
       plans.ranges(e).size()!=2u || plans.ranges(a)[0].begin!=0u)
        throw std::runtime_error("Distinct dispatch declarations lost their access ranges");
    bool rejected=false;
    try { prepare(1u,invalid); }
    catch(const std::invalid_argument&) { rejected=true; }
    if(!rejected || prepare(1u,indirect)!=e)
        throw std::runtime_error("Malformed access reused or invalidated a valid range plan");

    auto phase=first;
    phase.share_resources();
    auto alternate=reader;
    alternate.share_resources();
    auto chunk0=phase;
    chunk0.indirect=DispatchIndirectArgs{8u,0u};
    auto chunk1=chunk0;
    chunk1.indirect->offset=16u;
    auto other_buffer=chunk0;
    other_buffer.indirect->buffer=9u;
    auto other_pipeline=phase;
    other_pipeline.pipeline=2u;
    const auto direct_plan=prepare(0u,phase);
    const auto alt_plan=prepare(0u,alternate);
    const auto chunk0_plan=prepare(0u,chunk0);
    const auto chunk1_plan=prepare(0u,chunk1);
    const auto other_buffer_plan=prepare(0u,other_buffer);
    const auto pipeline_plan=prepare(2u,other_pipeline);
    const auto initial_builds=builds,initial_resolutions=resolutions;
    for(unsigned iteration=0u;iteration<64u;++iteration) {
        chunk0.push_constants={static_cast<std::uint8_t>(iteration)};
        if(prepare(0u,chunk0)!=chunk0_plan ||
           prepare(0u,chunk1)!=chunk1_plan ||
           prepare(0u,alternate)!=alt_plan ||
           prepare(0u,phase)!=direct_plan ||
           prepare(0u,other_buffer)!=other_buffer_plan ||
           prepare(2u,other_pipeline)!=pipeline_plan)
            throw std::runtime_error("Alternating launches rebuilt a shared range plan");
    }
    if(builds!=initial_builds || resolutions!=initial_resolutions ||
       plans.ranges(direct_plan).size()!=1u ||
       plans.ranges(chunk0_plan)[1].begin!=0u ||
       plans.ranges(chunk1_plan)[1].begin!=16u ||
       plans.ranges(other_buffer_plan)[1].buffer!=9u ||
       plans.ranges(alt_plan)[0].writes)
        throw std::runtime_error("Shared resource identity lost physical or indirect dependencies");
    auto mixed=phase;
    mixed.buffers=first.buffers;
    rejected=false;
    try { prepare(0u,mixed); }
    catch(const std::invalid_argument&) { rejected=true; }
    if(!rejected)
        throw std::runtime_error("Shared preparation accepted mixed resource ownership");
}

void verify_buffer_ranges() {
    using fyzz::compute::PendingBufferRanges;
    PendingBufferRanges pending;
    const auto expect=[&](std::size_t begin,std::size_t end,
                          bool writes,bool conflict) {
        if(pending.conflicts(begin,end,writes)!=conflict)
            throw std::runtime_error("Incorrect D3D12 buffer ordering dependency");
    };
    pending.record(0u,32u,false);
    expect(16u,48u,false,false);
    expect(16u,48u,true,true);
    expect(32u,64u,true,false);
    pending.record(64u,96u,true);
    expect(80u,112u,false,true);
    expect(80u,112u,true,true);
    expect(32u,64u,true,true);
    // One resource barrier orders all preceding accesses.
    pending.clear();
    expect(0u,128u,true,false);
    // Aliased views of a single dispatch contribute all their ranges.
    pending.record(64u,128u,false);
    pending.record(0u,64u,true);
    pending.record(32u,96u,true);
    expect(92u,96u,false,true);
    expect(96u,128u,false,false);
    expect(96u,128u,true,true);
    expect(128u,160u,true,true);
    expect(128u,160u,false,false);
    pending.clear();
    for(std::size_t i=128u;i>0u;--i) {
        const auto begin=(i-1u)*4u;
        expect(begin,begin+4u,true,i!=128u);
        expect(begin,begin+4u,false,false);
        pending.record(begin,begin+4u,true);
    }
    expect(0u,512u,false,true);
    expect(512u,516u,false,false);
    // Reader intervals are needed only until the first writer in an epoch.
    pending.clear();
    for(std::size_t i=0u;i<64u;++i)
        pending.record(i*8u,i*8u+4u,false);
    expect(16u,20u,true,true);
    expect(20u,24u,true,false);
    pending.record(20u,24u,true);
    for(std::size_t i=0u;i<64u;++i)
        pending.record(i*8u,i*8u+4u,false);
    expect(16u,20u,false,false);
    expect(20u,24u,false,true);
    expect(24u,28u,true,true);
    pending.clear();
    expect(16u,20u,true,false);
    pending.record(16u,20u,false);
    expect(16u,20u,true,true);
}

void verify_cache_working_set() {
    fyzz::compute::CompletedStagingCache<unsigned> cache;
    unsigned released=0u;
    const auto release=[&](unsigned id) noexcept { released|=1u<<id; };
    cache.recycle(1u,4096u,release);
    if(cache.acquire(64u,release).capacity)
        throw std::runtime_error("Peak staging reused for a much smaller request");
    cache.recycle(2u,64u,release);
    cache.recycle(3u,96u,release);
    for(std::size_t i=0u;i<cache.reuse_window;++i) {
        auto entry=cache.acquire(48u,release);
        if(entry.resource!=2u || entry.capacity!=64u)
            throw std::runtime_error("Readback cache lost a near-sized working allocation");
        cache.recycle(entry.resource,entry.capacity,release);
    }
    if(released!=((1u<<1u)|(1u<<3u)) ||
       cache.acquire(4096u,release).capacity)
        throw std::runtime_error("Idle peak readback storage was not reclaimed");
    cache.recycle(4u,4096u,release);
    cache.recycle(5u,128u,release);
    cache.recycle(6u,256u,release);
    // A recent 64-byte entry must outlive older, larger allocations.
    auto entry=cache.acquire(64u,release);
    if(entry.resource!=2u)
        throw std::runtime_error("Readback cache lost best-fit storage");
    cache.recycle(entry.resource,entry.capacity,release);
    cache.recycle(7u,512u,release);
    if((released&(1u<<4u))==0u || (released&(1u<<2u))!=0u)
        throw std::runtime_error("Readback cache eviction did not follow demand");
}

} // namespace

int main() {
    try {
        verify_range_hazards();
        verify_fragmented_range_rewrite();
        verify_operation_ranges();
        verify_dispatch_range_plans();
        verify_buffer_ranges();
        verify_cache_working_set();
        using namespace fyzz::compute;
#if defined(FYZZXYZZY_TEST_D3D12)
        Context context(Backend::D3D12);
#else
        Context context(Backend::Vulkan);
#endif
        std::array<std::uint32_t,64u> input{};
        for(std::uint32_t i=0u;i<input.size();++i)
            input[i]=i*29u+13u;
        const auto gpu=context.create_buffer(
            sizeof(input),MemoryPlacement::DeviceLocal);
        context.upload(gpu,0u,input.data(),sizeof(input));

        constexpr std::uint32_t sentinel=0x5a17cd03u;
        std::array<std::uint32_t,3u> first{};
        std::array<std::uint32_t,11u> second{};
        first.fill(sentinel);
        second.fill(sentinel);
        const std::array<DownloadSpan,1u> small{{
            {gpu,0u,first.data(),sizeof(first)}
        }};
        const std::array<DownloadSpan,1u> large{{
            {gpu,20u*sizeof(std::uint32_t),second.data(),sizeof(second)}
        }};
        const auto first_id=context.submit_download_batch(small);
        const auto second_id=context.submit_download_batch(large);
        if(first[0]!=sentinel || second[0]!=sentinel)
            throw std::runtime_error(
                "Queued GPU readbacks published without a host completion");
        // Completion of a later queue reference releases its earlier
        // GPU users without retiring either borrowed readback.
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(10);
        while(context.buffer_in_use(gpu)) {
            if(std::chrono::steady_clock::now()>=deadline)
                throw std::runtime_error("Completed buffer reference was not observed");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if(!context.submission_complete(first_id) ||
           !context.submission_complete(second_id) ||
           first[0]!=sentinel || second[0]!=sentinel)
            throw std::runtime_error("Completion query retired a borrowed readback");
        context.finish_download_batch(second_id,true);
        for(std::size_t i=0u;i<second.size();++i)
            if(second[i]!=input[20u+i])
                throw std::runtime_error(
                    "Later readback did not preserve its own staging");
        if(first[0]!=sentinel || first[2]!=sentinel)
            throw std::runtime_error(
                "Later readback published the earlier Sc-owned output");
        context.finish_download_batch(first_id,true);
        for(std::size_t i=0u;i<first.size();++i)
            if(first[i]!=input[i])
                throw std::runtime_error(
                    "Earlier readback was corrupted by later staging");

        first.fill(sentinel);
        second.fill(sentinel);
        const auto live_id=context.submit_download_batch(large);
        const auto discarded_id=context.submit_download_batch(small);
        context.finish_download_batch(discarded_id,false);
        if(first[0]!=sentinel || first[2]!=sentinel)
            throw std::runtime_error(
                "Rejected readback mutated the caller-owned output");
        context.finish_download_batch(live_id,true);
        for(std::size_t i=0u;i<second.size();++i)
            if(second[i]!=input[20u+i])
                throw std::runtime_error(
                    "Abandoning one readback lost an independent result");
        first.fill(sentinel);
        second.fill(sentinel);
        const auto cancelled=context.submit_download_batch(small);
        if(!context.cancel_download_batch(cancelled))
            throw std::runtime_error("Readback cancellation retired its native token");
        const auto successor=context.submit_download_batch(large);
        const std::array<SubmissionId,2> cancelled_join{{cancelled,successor}};
        context.wait_submissions(cancelled_join);
        context.finish_download_batch(successor,true);
        for(std::size_t i=0u;i<second.size();++i)
            if(second[i]!=input[20u+i])
                throw std::runtime_error("Cancelled readback contaminated successor");
        if(first[0]!=sentinel || first[2]!=sentinel)
            throw std::runtime_error("Cancelled native readback published results");
        const auto reaped=context.submit_download_batch(small);
        context.wait_submission(reaped);
        if(context.cancel_download_batch(reaped) ||
           first[0]!=sentinel || first[2]!=sentinel)
            throw std::runtime_error("Cancelling reaped readback lost publication ownership");

        // Adjacent source spans can share one device copy while retaining
        // independent host destinations and the original publication order.
        first.fill(sentinel);
        second.fill(sentinel);
        std::array<std::uint32_t,2u> repeated{};
        repeated.fill(sentinel);
        const std::array<DownloadSpan,3u> scattered{{
            {gpu,sizeof(first),second.data(),sizeof(second)},
            {gpu,4u,repeated.data(),sizeof(repeated)},
            {gpu,0u,first.data(),sizeof(first)}
        }};
        const auto scatter_id=context.submit_download_batch(scattered);
        if(first[0]!=sentinel || second[0]!=sentinel || repeated[0]!=sentinel)
            throw std::runtime_error("Scattered readback published before completion");
        context.finish_download_batch(scatter_id,true);
        for(std::size_t i=0u;i<first.size();++i)
            if(first[i]!=input[i])
                throw std::runtime_error("Adjacent readback lost its first destination");
        for(std::size_t i=0u;i<second.size();++i)
            if(second[i]!=input[first.size()+i])
                throw std::runtime_error("Adjacent readback lost its second destination");
        if(repeated[0]!=input[1] || repeated[1]!=input[2])
            throw std::runtime_error("Overlapping source readback lost its destination");

        const std::array<DownloadSpan,2u> aliased{{
            {gpu,8u,first.data(),sizeof(first)},
            {gpu,0u,first.data()+1u,2u*sizeof(std::uint32_t)}
        }};
        context.finish_download_batch(context.submit_download_batch(aliased),true);
        if(first[0]!=input[2] || first[1]!=input[0] || first[2]!=input[1])
            throw std::runtime_error("Readback planning changed host publication order");

        first.fill(sentinel);
        second.fill(sentinel);
        const std::array<DownloadSpan,3u> bridged{{
            {gpu,80u,second.data(),sizeof(second),false,68u},
            {gpu,8u,nullptr,4u,true},
            {gpu,0u,first.data(),sizeof(first)}
        }};
        const auto plan=plan_readback(bridged);
        if(plan.copies.size()!=1u || plan.bytes!=124u ||
           plan.outputs[0].offset!=80u || plan.outputs[0].bytes!=sizeof(second) ||
           plan.outputs[1].offset!=8u || plan.outputs[1].bytes!=4u)
            throw std::runtime_error("Authorized source gap was not coalesced exactly");
        auto separated=bridged;
        separated[0].source_merge_prefix=64u;
        if(plan_readback(separated).copies.size()!=2u)
            throw std::runtime_error("Readback crossed an unauthorized source gap");
        {
            const auto lease=context.acquire_download_batch(
                context.submit_download_batch(bridged));
            std::uint32_t value=0u;
            std::memcpy(&value,lease.view(1u).data(),sizeof(value));
            if(value!=input[2u])
                throw std::runtime_error("Coalesced mapped witness lost its original extent");
        }
        for(std::size_t i=0u;i<first.size();++i)
            if(first[i]!=input[i])
                throw std::runtime_error("Coalesced readback changed first destination");
        for(std::size_t i=0u;i<second.size();++i)
            if(second[i]!=input[20u+i])
                throw std::runtime_error("Coalesced readback changed second destination");
        auto invalid_prefix=small;
        invalid_prefix[0].source_merge_prefix=4u;
        bool rejected_prefix=false;
        try { context.finish_download_batch(context.submit_download_batch(invalid_prefix),false); }
        catch(const std::invalid_argument&) { rejected_prefix=true; }
        if(!rejected_prefix)
            throw std::runtime_error("Readback accepted a prefix outside source storage");

        // Mapped results retain their physical storage independently of
        // later publication, cancellation and staging reuse.
        first.fill(sentinel);
        const std::array<DownloadSpan,3u> mapped_outputs{{
            {gpu,8u,nullptr,16u,true},
            {gpu,0u,first.data(),sizeof(first)},
            {gpu,0u,nullptr,12u,true}
        }};
        const auto mapped_id=context.submit_download_batch(mapped_outputs);
        bool wrong_publication=false;
        try { context.finish_download_batch(mapped_id,true); }
        catch(const std::logic_error&) { wrong_publication=true; }
        if(!wrong_publication || first[0]!=sentinel)
            throw std::runtime_error("Mapped batch accepted copied publication");
        const auto read_word=[](std::span<const std::uint8_t> bytes,std::size_t index) {
            std::uint32_t value=0u;
            std::memcpy(&value,bytes.data()+index*4u,4u);
            return value;
        };
        {
            const auto lease=context.acquire_download_batch(mapped_id);
            const auto first_view=lease.view(0u),overlap=lease.view(2u);
            if(first_view.size()!=16u || overlap.size()!=12u ||
               first_view.data()!=overlap.data()+8u ||
               first[0]!=input[0] || first[2]!=input[2])
                throw std::runtime_error("Mapped readback lost source or copied output");
            bool rejected_view=false;
            try { (void)lease.view(1u); }
            catch(const std::logic_error&) { rejected_view=true; }
            if(!rejected_view)
                throw std::runtime_error("Copied destination exposed as a mapped view");
            bool rejected_cancel=false;
            try { context.cancel_download_batch(mapped_id); }
            catch(const std::logic_error&) { rejected_cancel=true; }
            if(!rejected_cancel)
                throw std::runtime_error("Live readback lease allowed cancellation");
            for(unsigned i=0u;i<6u;++i) {
                const auto next=context.submit_download_batch(mapped_outputs);
                const auto later=context.acquire_download_batch(next);
                if(later.view(0u).data()==first_view.data() ||
                   read_word(first_view,3u)!=input[5u] ||
                   read_word(overlap,2u)!=input[2u])
                    throw std::runtime_error("Live mapped staging was recycled");
            }
        }
        // A rejected mapped epoch publishes neither the mapped nor copied outputs.
        first.fill(sentinel);
        context.finish_download_batch(context.submit_download_batch(mapped_outputs),false);
        if(first[0]!=sentinel)
            throw std::runtime_error("Discarded mapped epoch published a copied output");
        try {
            const auto lease=context.acquire_download_batch(
                context.submit_download_batch(mapped_outputs));
            throw std::runtime_error("Rejected numerical consumer");
        }catch(const std::runtime_error&) {}
        {
            const auto lease=context.acquire_download_batch(
                context.submit_download_batch(mapped_outputs));
            if(read_word(lease.view(0u),0u)!=input[2u])
                throw std::runtime_error("Mapped readback failed after consumer rejection");
        }

        std::array<std::uint32_t,64u> peak{};
        const std::array<DownloadSpan,1u> peak_download{{
            {gpu,0u,peak.data(),sizeof(peak)}
        }};
        context.finish_download_batch(context.submit_download_batch(peak_download),true);
        if(peak!=input)
            throw std::runtime_error("Peak readback lost source data");
        for(std::uint32_t round=0u;round<6u;++round) {
            first.fill(sentinel);
            second.fill(sentinel);
            const auto earlier=context.submit_download_batch(small);
            const auto later=context.submit_download_batch(large);
            context.finish_download_batch(later,true);
            context.finish_download_batch(earlier,true);
            for(std::size_t i=0u;i<first.size();++i)
                if(first[i]!=input[i])
                    throw std::runtime_error(
                        "Reused small readback staging lost source data");
            for(std::size_t i=0u;i<second.size();++i)
                if(second[i]!=input[20u+i])
                    throw std::runtime_error(
                        "Reused large readback staging lost source data");
        }
        const auto staging=context.create_buffer(
            sizeof(input),MemoryPlacement::Upload);
        bool rejected=false;
        try {
            context.map_buffer(staging,HostMapAccess::Read);
        }catch(const std::invalid_argument&) { rejected=true; }
        if(!rejected)
            throw std::runtime_error("Upload storage allowed CPU read mapping");
        auto* mapped=static_cast<std::uint32_t*>(
            context.map_buffer(staging,HostMapAccess::Write));
        for(std::size_t i=0u;i<input.size();++i)mapped[i]=input[i]+1000u;
        context.unmap_buffer(staging);
        rejected=false;
        try {
            context.submit_copy_buffer(gpu,0u,staging,0u,sizeof(input));
        }catch(const std::invalid_argument&) { rejected=true; }
        if(!rejected)
            throw std::runtime_error("Upload storage allowed GPU destination");
        std::vector<BatchCommand> batch{
            CopyCommand{staging,0u,gpu,0u,sizeof(first)},
            CopyCommand{staging,sizeof(first),gpu,sizeof(first),4u},
            CopyCommand{staging,20u*sizeof(std::uint32_t),gpu,
                        20u*sizeof(std::uint32_t),sizeof(second)},
            // Overlapping destinations must retain last-writer order.
            CopyCommand{staging,40u*sizeof(std::uint32_t),gpu,4u,4u}
        };
        // Rejected producers neither execute earlier operations nor
        // publish a readback; the same output can be submitted again.
        const auto prior_upload=context.submit_upload_buffer(
            gpu,17u*4u,&input[17u],4u);
        auto invalid_batch=batch;
        invalid_batch.emplace_back(UploadCommand{gpu,16u*4u,{0u,0u,0u,0u}});
        invalid_batch.emplace_back(CopyCommand{gpu,0u,gpu,0u,4u});
        const auto invalid_size=invalid_batch.size();
        peak.fill(sentinel);
        rejected=false;
        try {
            context.submit_batch_with_readback(invalid_batch,peak_download);
        }catch(const std::invalid_argument&) {rejected=true;}
        if(!rejected || peak[0]!=sentinel || peak.back()!=sentinel ||
           invalid_batch.size()!=invalid_size)
            throw std::runtime_error("Rejected producer published or modified its command batch");
        context.wait_submission(prior_upload);
        context.finish_download_batch(
            context.submit_batch_with_readback(batch,peak_download),true);
        for(std::size_t i=0u;i<input.size();++i) {
            const bool written=i<=first.size() ||
                (i>=20u && i<20u+second.size());
            const auto expected=i==1u?input[40u]+1000u:
                input[i]+(written?1000u:0u);
            if(peak[i]!=expected)
                throw std::runtime_error("Mapped upload lost ordered copy or untouched range");
        }
        // Standalone and batched transfers share one ordered queue.
        // Read the later result first while the earlier ticket is live.
        const auto replacement=input[9u]+2000u;
        const auto single=context.submit_upload_buffer(
            gpu,9u*sizeof(std::uint32_t),&replacement,sizeof(replacement));
        const auto copied=context.submit_copy_buffer(
            gpu,9u*sizeof(std::uint32_t),gpu,10u*sizeof(std::uint32_t),4u);
        context.finish_download_batch(
            context.submit_download_batch(peak_download),true);
        if(peak[9u]!=replacement || peak[10u]!=replacement)
            throw std::runtime_error("Standalone transfer lost ordered dependency");
        const std::array<SubmissionId,2u> ordered{{single,copied}};
        context.wait_submissions(ordered);
        // Synchronous transfer observes the same destination and preserves
        // neighboring data; no independently recorded copy path is needed.
        std::uint32_t observed=0u;
        context.download(gpu,10u*sizeof(std::uint32_t),&observed,sizeof(observed));
        if(observed!=replacement)
            throw std::runtime_error("Synchronous transfer lost ordered result");
        // Retired handles must preserve pending GPU transfer resources.
        const auto retired=context.create_buffer(sizeof(input),MemoryPlacement::DeviceLocal);
        const auto retired_upload=context.submit_upload_buffer(
            retired,0u,input.data(),sizeof(input));
        const auto retired_copy=context.submit_copy_buffer(
            retired,0u,retired,32u*4u,32u*4u);
        const std::array<DownloadSpan,1u> retired_download{{
            {retired,0u,peak.data(),sizeof(peak)}
        }};
        const auto retired_readback=context.submit_download_batch(retired_download);
#if defined(FYZZXYZZY_PROFILE_GPU)
        auto& buffer_events=fyzz::hardware_profile::archive.buffers;
        const auto retirement_begin=buffer_events.size();
        const auto count_retirement_events=[&](std::string_view action) {
            std::size_t count=0u;
            for(std::size_t i=retirement_begin;i<buffer_events.size();++i) {
                const auto& event=buffer_events[i];
                if(event.buffer==retired && action==event.action &&
                   event.bytes==sizeof(input))++count;
            }
            return count;
        };
#endif
        context.retire_buffer(retired);
#if defined(FYZZXYZZY_PROFILE_GPU)
        if(count_retirement_events("defer")!=1u ||
           count_retirement_events("reclaim")!=0u)
            throw std::runtime_error("Buffer trace did not preserve deferred ownership");
#endif
        context.finish_download_batch(retired_readback,true);
#if defined(FYZZXYZZY_PROFILE_GPU)
        if(count_retirement_events("reclaim")!=1u)
            throw std::runtime_error("Buffer trace omitted fence-delayed reclamation");
#endif
        for(std::size_t i=0u;i<peak.size();++i)
            if(peak[i]!=input[i%32u])
                throw std::runtime_error("Retired buffer lost a pending transfer");
        const std::array<SubmissionId,2u> retired_tokens{{retired_upload,retired_copy}};
        context.wait_submissions(retired_tokens);
        const auto small_copy=context.submit_copy_buffer(gpu,0u,gpu,4u,4u);
        context.wait_submission(small_copy);
        context.download(gpu,0u,first.data(),sizeof(first));
        if(first[0]!=first[1])
            throw std::runtime_error("Small relocation after peak lost source data");
        // Dependent relocations consume earlier writes within and across submissions.
        std::vector<BatchCommand> relocations{
            CopyCommand{gpu,9u*4u,gpu,11u*4u,4u},
            CopyCommand{gpu,11u*4u,gpu,12u*4u,4u}
        };
        context.finish_download_batch(
            context.submit_batch_with_readback(relocations,peak_download),true);
        if(peak[11u]!=replacement || peak[12u]!=replacement)
            throw std::runtime_error("Dependent relocations lost intra-batch ordering");
        const auto reused_copy=context.submit_copy_buffer(gpu,12u*4u,gpu,13u*4u,4u);
        context.finish_download_batch(
            context.submit_download_batch(peak_download),true);
        if(peak[13u]!=replacement)
            throw std::runtime_error("Direct relocation lost submission ordering");
        context.wait_submission(reused_copy);
        // Adjacent upload spans may coalesce; overlapping spans must retain
        // last-writer order even when their host sources are disjoint.
        const std::array<std::uint32_t,2> upload_pair{71u,83u};
        const std::uint32_t upload_tail=97u,upload_overlap=109u;
        const std::vector<UploadSpan> adjacent_uploads{
            {gpu,0u,upload_pair.data(),sizeof(upload_pair)},
            {gpu,sizeof(upload_pair),&upload_tail,sizeof(upload_tail)},
            {gpu,4u,&upload_overlap,sizeof(upload_overlap)}};
        context.wait_submission(context.submit_upload_batch(adjacent_uploads));
        first.fill(sentinel);
        context.finish_download_batch(context.submit_download_batch(small),true);
        if(first[0]!=upload_pair[0] || first[1]!=upload_overlap ||
           first[2]!=upload_tail)
            throw std::runtime_error("Adjacent upload lost last-writer order");

        std::vector<BatchCommand> contiguous_transfers{
            CopyCommand{staging,0u,gpu,0u,4u},
            CopyCommand{staging,4u,gpu,4u,4u},
            UploadCommand{gpu,8u,{17u,0u,0u,0u}},
            UploadCommand{gpu,12u,{23u,0u,0u,0u}},
            UploadCommand{gpu,8u,{29u,0u,0u,0u}}};
        context.finish_download_batch(
            context.submit_batch_with_readback(contiguous_transfers,peak_download),true);
        if(peak[0]!=input[0]+1000u || peak[1]!=input[1]+1000u ||
           peak[2]!=29u || peak[3]!=23u || peak[4]!=input[4])
            throw std::runtime_error("Ordered contiguous transfers changed data or publication order");

        // Both upload paths own immutable staging independently of caller
        // storage and outstanding readback publication.
        for(std::uint32_t round=0u;round<6u;++round) {
            std::uint32_t value=200u+round,old_snapshot=sentinel,new_snapshot=sentinel;
            const std::array<DownloadSpan,1u> old_output{{
                {gpu,0u,&old_snapshot,sizeof(old_snapshot)}}};
            const std::array<DownloadSpan,1u> new_output{{
                {gpu,0u,&new_snapshot,sizeof(new_snapshot)}}};
            const auto upload_id=context.submit_upload_buffer(
                gpu,0u,&value,sizeof(value));
            value=sentinel;
            const auto old_id=context.submit_download_batch(old_output);
            std::vector<BatchCommand> producer{
                UploadCommand{gpu,0u,{static_cast<std::uint8_t>(round+100u),0u,0u,0u}}};
            const auto new_id=context.submit_batch_with_readback(producer,new_output);
            producer.clear();
            context.finish_download_batch(new_id,true);
            if(new_snapshot!=round+100u || old_snapshot!=sentinel)
                throw std::runtime_error("Ordered upload lost independent readback ownership");
            context.wait_submission(upload_id);
            context.finish_download_batch(old_id,true);
            if(old_snapshot!=round+200u)
                throw std::runtime_error("Upload staging lost its immutable source bytes");
        }

#if defined(FYZZXYZZY_PROFILE_GPU)
        // Both backend traces include the actual ordered readback copies.
        std::vector<BatchCommand> traced_copy{CopyCommand{gpu,9u*4u,gpu,10u*4u,4u}};
        if(context.profile_batch_gpu_nanoseconds(traced_copy).has_value()) {
            auto& events=fyzz::hardware_profile::archive.gpu;
            const std::array<DownloadSpan,2u> outputs{{small[0],large[0]}};
            const auto verify_trace=[&](bool fused) {
                const auto start=events.size();
                const auto id=fused?context.submit_batch_with_readback(traced_copy,outputs):
                    context.submit_download_batch(outputs);
                context.finish_download_batch(id,true);
                const std::size_t producer_count=fused?1u:0u;
#if defined(FYZZXYZZY_TEST_D3D12)
                const std::array<std::size_t,2u> expected{outputs[0].bytes,outputs[1].bytes};
#else
                const std::array<std::size_t,1u> expected{outputs[0].bytes+outputs[1].bytes};
#endif
                if(events.size()!=start+producer_count+expected.size())
                    throw std::runtime_error("GPU trace omitted native readback operations");
                for(std::size_t i=0u;i<expected.size();++i) {
                    const auto& event=events[start+producer_count+i];
                    if(event.submission!=id || event.op!=producer_count+i ||
                       event.pipeline!=0u || event.bytes!=expected[i])
                        throw std::runtime_error("GPU trace lost readback identity or extent");
                }
            };
            verify_trace(false);
            verify_trace(true);
            const auto verify_merged_trace=[&](bool fused) {
                const auto start=events.size();
                const auto id=fused?context.submit_batch_with_readback(traced_copy,scattered):
                    context.submit_download_batch(scattered);
                context.finish_download_batch(id,true);
                const std::size_t producer_count=fused?1u:0u;
                if(events.size()!=start+producer_count+1u)
                    throw std::runtime_error("Readback union emitted redundant copies");
                const auto& event=events[start+producer_count];
                if(event.submission!=id || event.op!=producer_count ||
                   event.pipeline!=0u || event.bytes!=sizeof(first)+sizeof(second))
                    throw std::runtime_error("Readback union changed its physical extent");
            };
            verify_merged_trace(false);
            verify_merged_trace(true);
#if defined(FYZZXYZZY_TEST_D3D12)
            {
                const auto start=events.size();
                const auto id=context.submit_batch_with_readback(
                    contiguous_transfers,peak_download);
                context.finish_download_batch(id,true);
                const std::array<std::size_t,4u> expected{8u,8u,4u,sizeof(peak)};
                if(events.size()!=start+expected.size())
                    throw std::runtime_error("Ordered contiguous transfers emitted redundant copies");
                for(std::size_t i=0u;i<expected.size();++i)
                    if(events[start+i].submission!=id || events[start+i].op!=i ||
                       events[start+i].pipeline!=0u || events[start+i].bytes!=expected[i])
                        throw std::runtime_error("Ordered transfer trace lost physical copy extent");
            }
#endif
            const std::array<std::uint32_t,2> values{31u,47u};
            const std::vector<UploadSpan> upload_spans{
                {gpu,0u,&values[0],sizeof(values[0])},
                {gpu,8u,&values[1],sizeof(values[1])}};
            const auto start=events.size();
            const auto upload_id=context.submit_upload_batch(upload_spans);
            context.wait_submission(upload_id);
#if defined(FYZZXYZZY_TEST_D3D12)
            const std::array<std::size_t,2u> expected_uploads{
                upload_spans[0].bytes,upload_spans[1].bytes};
#else
            const std::array<std::size_t,1u> expected_uploads{
                upload_spans[0].bytes+upload_spans[1].bytes};
#endif
            if(events.size()!=start+expected_uploads.size())
                throw std::runtime_error("GPU trace omitted standalone upload operations");
            for(std::size_t i=0u;i<expected_uploads.size();++i) {
                const auto& event=events[start+i];
                if(event.submission!=upload_id || event.op!=i ||
                   event.pipeline!=0u || event.bytes!=expected_uploads[i])
                    throw std::runtime_error("GPU trace lost upload identity or extent");
            }
        }
#endif
        context.destroy_buffer(staging);
        context.destroy_buffer(gpu);
        std::cout<<"Compute independent readback ownership PASS\n";
        return 0;
    }catch(const std::exception& error) {
        std::cerr<<"Compute independent readback ownership FAILED: "
                 <<error.what()<<'\n';
        return 1;
    }
}
