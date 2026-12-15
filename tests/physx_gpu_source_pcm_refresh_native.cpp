// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

#include "physx_gpu/source_pcm_refresh_native.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace {
using namespace fyzz;
using namespace fyzz::compute;
using namespace fyzz::physx_gpu;

void require(bool ok,const char* message) {
    if(!ok)throw std::runtime_error(message);
}

void verify(Context& context,ShaderBinary shader,ShaderBinary journal_shader) {
    constexpr std::uint32_t count=128u*129u+17u;
    constexpr std::uint32_t edge_capacity=count*3u;
    constexpr std::uint32_t dynamic=1u<<16u;
    constexpr std::uint32_t sleeping=native::gpu_dy_candidate_sleeping_bit;
    constexpr std::uint32_t kinematic=native::gpu_dy_candidate_kinematic_bit;
    constexpr std::uint32_t live=1u<<18u;
    constexpr std::uint32_t active=native::gpu_dy_candidate_active_bit;
    std::vector<std::uint32_t> order(count);
    std::vector<native::GpuDyCandidateContact> contacts(edge_capacity);
    std::vector<SourcePcmBoxPairNative> routes(edge_capacity);
    // Sparse manager handles, initially descending in source order.
    // Dynamic/static, dynamic/dynamic and kinematic/dynamic are represented.
    std::array<std::uint32_t,6> actors{
        live|dynamic|sleeping,live,live|dynamic|active,
        live|dynamic,live|kinematic,live|dynamic|sleeping};
    for(std::uint32_t i=0u;i<count;++i) {
        const auto edge=(count-1u-i)*3u+1u;
        order[i]=edge;
        switch(i%7u) {
        case 0u:contacts[edge]={0u,1u,0u};break;
        case 1u:contacts[edge]={2u,1u,0u};break;
        case 2u:contacts[edge]={0u,5u,0u};break;
        case 3u:contacts[edge]={3u,1u,0u};break;
        case 4u:contacts[edge]={0u,4u,0u};break;
        case 5u:contacts[edge]={0u,2u,0u};break;
        default:contacts[edge]={5u,1u,0u};break;
        }
        routes[edge].candidate_capacity=16u|
            (i%131u==0u?source_pcm_reset_cache_bit|source_pcm_prior_touch_bit:0u);
    }
    const auto order_bytes=order.size()*sizeof(order[0]);
    const auto contact_bytes=contacts.size()*sizeof(contacts[0]);
    const auto route_bytes=routes.size()*sizeof(routes[0]);
    const auto work_bytes=SourcePcmRefreshNativeStage::prefix_bytes(count);
    const auto schedule_bytes=SourcePcmRefreshNativeStage::schedule_bytes(count);
    constexpr auto indirect_bytes=SourcePcmRefreshNativeStage::indirect_bytes;
    const auto edge_bytes=std::size_t(edge_capacity)*240u;
    const auto witness_bytes=std::size_t(edge_capacity)*84u;
    const auto journal_bytes=std::size_t(count)*SourceScContactHistoryNativeStage::pcm_record_bytes;
    const auto order_buffer=context.create_buffer(order_bytes);
    const auto contact_buffer=context.create_buffer(contact_bytes);
    const auto actor_buffer=context.create_buffer(sizeof(actors));
    const auto route_buffer=context.create_buffer(route_bytes);
    const auto prefix_buffer=context.create_buffer(work_bytes);
    const auto schedule_buffer=context.create_buffer(schedule_bytes);
    const auto args_buffer=context.create_buffer(indirect_bytes,MemoryPlacement::DeviceLocal);
    const auto edge_buffer=context.create_buffer(edge_bytes);
    const auto witness_buffer=context.create_buffer(witness_bytes);
    const auto journal_buffer=context.create_buffer(journal_bytes);
    CudaDeviceAddressMap addresses;
    const auto order_address=addresses.register_slice(order_buffer,0u,order_bytes);
    const auto contact_address=addresses.register_slice(contact_buffer,0u,contact_bytes);
    const auto actor_address=addresses.register_slice(actor_buffer,0u,sizeof(actors));
    const auto route_address=addresses.register_slice(route_buffer,0u,route_bytes);
    const auto prefix_address=addresses.register_slice(prefix_buffer,0u,work_bytes);
    const auto schedule_address=addresses.register_slice(schedule_buffer,0u,schedule_bytes);
    const auto args_address=addresses.register_slice(args_buffer,0u,indirect_bytes);
    const auto edge_address=addresses.register_slice(edge_buffer,0u,edge_bytes);
    const auto witness_address=addresses.register_slice(witness_buffer,0u,witness_bytes);
    const auto journal_address=addresses.register_slice(journal_buffer,0u,journal_bytes);
    const auto journal_args=args_address+SourcePcmRefreshNativeStage::journal_args_offset;
    SourcePcmRefreshNativeStage stage(context,std::move(shader));
    SourceScContactHistoryNativeStage history(context,std::move(journal_shader));
    using Phase=SourceScContactHistoryNativeStage::Phase;
    context.upload(contact_buffer,0u,contacts.data(),contact_bytes);
    const auto run=[&](std::uint32_t candidates,bool verify_journal=false) {
        std::vector<std::uint32_t> expected;
        for(std::uint32_t i=0u;i<candidates;++i) {
            const auto edge=order[i];
            const auto a=actors[contacts[edge].node_a],b=actors[contacts[edge].node_b];
            const bool dormant=((a|b)&kinematic)==0u &&
                ((a|b)&dynamic)!=0u &&
                (!(a&dynamic) || (a&sleeping)) &&
                (!(b&dynamic) || (b&sleeping));
            if(!dormant || (routes[edge].candidate_capacity&source_pcm_reset_cache_bit))
                expected.push_back(edge);
        }
        context.upload(order_buffer,0u,order.data(),order_bytes);
        context.upload(actor_buffer,0u,actors.data(),sizeof(actors));
        context.upload(route_buffer,0u,routes.data(),route_bytes);
        std::vector<std::uint32_t> actual(std::size_t(count)+1u,0xffffffffu);
        context.upload(schedule_buffer,0u,actual.data(),schedule_bytes);
        std::vector<std::uint32_t> original_edges,original_witnesses;
        if(verify_journal) {
            original_edges.resize(edge_bytes/4u);
            original_witnesses.resize(witness_bytes/4u);
            for(std::uint32_t i=0u;i<original_edges.size();++i)
                original_edges[i]=0x10000000u+i;
            for(std::uint32_t i=0u;i<original_witnesses.size();++i)
                original_witnesses[i]=0x20000000u+i;
            context.upload(edge_buffer,0u,original_edges.data(),edge_bytes);
            context.upload(witness_buffer,0u,original_witnesses.data(),witness_bytes);
        }
        SourceSapDmaNative stream(context,addresses);
        stage.append(stream,addresses,order_address,contact_address,actor_address,
            route_address,prefix_address,schedule_address,args_address,candidates,
            edge_capacity,static_cast<std::uint32_t>(actors.size()));
        if(verify_journal)
            history.append(stream,addresses,Phase::SnapshotSelected,schedule_address,
                edge_address,journal_address,witness_address,candidates,edge_capacity,
                0u,0u,journal_args);
        stream.wait_at_fetch();
        std::array<std::uint32_t,6> args{};
        context.download(args_buffer,0u,args.data(),sizeof(args));
        context.download(schedule_buffer,0u,actual.data(),schedule_bytes);
        const auto selected=actual[0];
        const auto groups=(selected*81u+127u)/128u;
        const auto x=SourceScContactHistoryNativeStage::selected_groups_x(
            context.device_info(),candidates);
        require(selected==expected.size() &&
                args==std::array<std::uint32_t,6>{(selected+63u)/64u,1u,1u,
                    std::min(groups,x),std::max(1u,(groups+x-1u)/x),1u},
            "Device PCM refresh extent or dispatch dimensions differ from membership");
        require(std::equal(expected.begin(),expected.end(),actual.begin()+1u) &&
                std::all_of(actual.begin()+1u+expected.size(),actual.end(),
                    [](auto edge){return edge==0xffffffffu;}),
            "Device PCM refresh lost source order or wrote outside its compact extent");
        std::vector<SourcePcmBoxPairNative> unchanged(routes.size());
        context.download(route_buffer,0u,unchanged.data(),route_bytes);
        require(std::memcmp(unchanged.data(),routes.data(),route_bytes)==0,
            "Refresh selection consumed a manager cache invalidation");
        if(verify_journal) {
            // Reject after changing the entire history. Restore must use
            // journal identities, not the now-invalid refresh ranks.
            std::fill(actual.begin()+1u,actual.end(),0xffffffffu);
            context.upload(schedule_buffer,4u,actual.data()+1u,order_bytes);
            constexpr std::uint32_t changed=0xabcdef01u;
            std::vector<std::uint32_t> restored_edges(original_edges.size(),changed);
            std::vector<std::uint32_t> restored_witnesses(original_witnesses.size(),changed);
            context.upload(edge_buffer,0u,restored_edges.data(),edge_bytes);
            context.upload(witness_buffer,0u,restored_witnesses.data(),witness_bytes);
            history.append(stream,addresses,Phase::RestoreSelected,schedule_address,
                edge_address,journal_address,witness_address,candidates,edge_capacity,
                0u,0u,journal_args);
            stream.wait_at_fetch();
            context.download(edge_buffer,0u,restored_edges.data(),edge_bytes);
            context.download(witness_buffer,0u,restored_witnesses.data(),witness_bytes);
            std::vector<bool> restored(edge_capacity);
            for(const auto edge:expected)restored[edge]=true;
            for(std::uint32_t edge=0u;edge<edge_capacity;++edge) {
                for(std::size_t i=std::size_t(edge)*60u;i<std::size_t(edge+1u)*60u;++i)
                    require(restored_edges[i]==(restored[edge]?original_edges[i]:changed),
                        "Selected PCM rollback changed the wrong cache");
                for(std::size_t i=std::size_t(edge)*21u;i<std::size_t(edge+1u)*21u;++i)
                    require(restored_witnesses[i]==(restored[edge]?original_witnesses[i]:changed),
                        "Selected PCM rollback changed the wrong witness");
            }
        }
        return selected;
    };
    const auto first=run(count,true);
    require(first>0u && first<count,"Mixed activity did not select a sparse refresh");
    // Activity changes and order edits do not require authored refresh ranks.
    actors[0]=live|dynamic|active;
    actors[2]=live|dynamic|sleeping;
    std::rotate(order.begin(),order.begin()+117u,order.end());
    require(run(count-19u)!=0u,"Authored wake lost its device refresh");
    // Every dynamic sleeps, including the actor released from kinematic mode.
    for(auto& word:actors)
        if(word&dynamic)word=live|dynamic|sleeping;
    actors[4]=live|dynamic|sleeping;
    for(auto& route:routes)route.candidate_capacity&=~(
        source_pcm_reset_cache_bit|source_pcm_prior_touch_bit);
    require(run(count,true)==0u,"Dormant epoch retained stale indirect work");
    const auto reset_edge=order[0];
    routes[reset_edge].candidate_capacity|=source_pcm_reset_cache_bit;
    require(run(count)==1u && run(1u,true)==1u,
        "A manager-local invalidation did not refresh dormant geometry");
    routes[reset_edge].candidate_capacity&=~source_pcm_reset_cache_bit;
    for(auto& word:actors)
        if(word&dynamic)word=live|dynamic|active;
    require(run(count)==count,"Awake epoch omitted candidate managers");
    for(const auto address:{order_address,contact_address,actor_address,route_address,
            prefix_address,schedule_address,args_address,edge_address,witness_address,
            journal_address})addresses.unregister_slice(address);
    for(const auto buffer:{order_buffer,contact_buffer,actor_buffer,route_buffer,
            prefix_buffer,schedule_buffer,args_buffer,edge_buffer,witness_buffer,
            journal_buffer})context.destroy_buffer(buffer);
}
}

int main(int argc,char** argv) {
    try {
        require(argc==3,"Expected source PCM refresh and history shaders");
        const auto load=[](const char* path) {
            std::ifstream file(path,std::ios::binary);
            require(bool(file),"Missing source PCM shader");
            ShaderBinary shader{};
#ifdef FYZZXYZZY_TEST_D3D12
            shader.format=ShaderFormat::Dxil;
#else
            shader.format=ShaderFormat::Spirv;
#endif
            shader.bytes.assign(std::istreambuf_iterator<char>{file},
                                std::istreambuf_iterator<char>{});
            return shader;
        };
#ifdef FYZZXYZZY_TEST_D3D12
        Context context(Backend::D3D12);
#else
        Context context(Backend::Vulkan);
#endif
        verify(context,load(argv[1]),load(argv[2]));
        std::cout<<"Source PCM device refresh selection PASS\n";
        return 0;
    }catch(const std::exception& error) {
        std::cerr<<"Source PCM device refresh selection FAILED: "<<error.what()<<'\n';
        return 1;
    }
}
