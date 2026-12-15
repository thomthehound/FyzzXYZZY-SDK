// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

#include "physx_gpu/source_pcm_refresh_native.h"
#include "physx_gpu/source_sc_box_transform_bounds_native.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <vector>

namespace {
using namespace fyzz;
using namespace fyzz::compute;
using namespace fyzz::physx_gpu;

void require(bool ok,const char* message) {
    if(!ok)throw std::runtime_error(message);
}

void verify(Context& context,ShaderBinary shader,ShaderBinary journal_shader,
            std::optional<ShaderBinary> candidate_shader) {
    constexpr std::uint32_t geometry_capacity=137u;
    const bool geometry_only=candidate_shader.has_value();
    const std::uint32_t count=geometry_only?geometry_capacity:128u*129u+17u;
    const std::uint32_t edge_capacity=count*3u;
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
        contacts[edge].kind=native::gpu_dy_candidate_pcm_bit;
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
    // Selector and journal suballocations share an arena, as in Sc.
    const std::size_t prefix_offset=4u;
    const auto schedule_offset=prefix_offset+work_bytes+4u;
    const auto journal_offset=schedule_offset+schedule_bytes+4u;
    const auto selector_buffer=context.create_buffer(journal_offset+journal_bytes);
    const auto args_buffer=context.create_buffer(indirect_bytes,MemoryPlacement::DeviceLocal);
    const auto edge_buffer=context.create_buffer(edge_bytes);
    const auto witness_buffer=context.create_buffer(witness_bytes);
    // Two sphere transforms, one touching and one separated from the plane.
    const std::array<std::array<float,8>,2> poses{{
        {0.f,0.f,0.f,1.f,0.f,0.75f,0.f,0.f},
        {0.f,0.f,0.f,1.f,0.f,2.f,0.f,0.f}}};
    std::array<SourceScBoxGeometryNative,2> geometry{};
    for(auto& shape:geometry) {
        shape.half_extents[0]=shape.half_extents[1]=shape.half_extents[2]=1.f;
        shape.geometry_kind=1u;
    }
    const auto pose_buffer=context.create_buffer(sizeof(poses));
    const auto geometry_buffer=context.create_buffer(sizeof(geometry));
    const auto result_buffer=context.create_buffer(geometry_capacity*40u);
    const auto continuation_buffer=context.create_buffer(12u,MemoryPlacement::DeviceLocal);
    context.upload(pose_buffer,0u,poses.data(),sizeof(poses));
    context.upload(geometry_buffer,0u,geometry.data(),sizeof(geometry));
    CudaDeviceAddressMap addresses;
    const auto order_address=addresses.register_slice(order_buffer,0u,order_bytes);
    const auto contact_address=addresses.register_slice(contact_buffer,0u,contact_bytes);
    const auto actor_address=addresses.register_slice(actor_buffer,0u,sizeof(actors));
    const auto route_address=addresses.register_slice(route_buffer,0u,route_bytes);
    const auto prefix_address=addresses.register_slice(selector_buffer,prefix_offset,work_bytes);
    const auto schedule_address=addresses.register_slice(selector_buffer,schedule_offset,schedule_bytes);
    const auto args_address=addresses.register_slice(args_buffer,0u,indirect_bytes);
    const auto edge_address=addresses.register_slice(edge_buffer,0u,edge_bytes);
    const auto witness_address=addresses.register_slice(witness_buffer,0u,witness_bytes);
    const auto journal_address=addresses.register_slice(selector_buffer,journal_offset,journal_bytes);
    const auto pose_address=addresses.register_slice(pose_buffer,0u,sizeof(poses));
    const auto geometry_address=addresses.register_slice(geometry_buffer,0u,sizeof(geometry));
    const auto result_address=addresses.register_slice(result_buffer,0u,geometry_capacity*40u);
    const auto continuation_address=addresses.register_slice(continuation_buffer,0u,12u);
    const auto journal_args=args_address+SourcePcmRefreshNativeStage::journal_args_offset;
    SourcePcmRefreshNativeStage stage(context,std::move(shader));
    SourceScContactHistoryNativeStage history(context,std::move(journal_shader));
    std::optional<SourcePcmBoxCandidatesNativeStage> candidates_stage;
    if(candidate_shader) {
        std::clog<<"PCM counted geometry: creating numerical pipeline\n"<<std::flush;
        candidates_stage.emplace(context,std::move(*candidate_shader));
    }
    std::clog<<"PCM counted fixture: pipelines initialized\n"<<std::flush;
    using Phase=SourceScContactHistoryNativeStage::Phase;
    context.upload(contact_buffer,0u,contacts.data(),contact_bytes);
    const auto run=[&](std::uint32_t candidates,bool verify_journal=false,
                       bool verify_geometry=false) {
        std::vector<std::uint32_t> expected;
        for(std::uint32_t i=0u;i<candidates;++i) {
            const auto edge=order[i];
            if(!(contacts[edge].kind&native::gpu_dy_candidate_pcm_bit))continue;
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
        context.upload(selector_buffer,schedule_offset,actual.data(),schedule_bytes);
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
        constexpr std::uint32_t poison=0xdeadbeefu;
        std::vector<std::uint32_t> numerical;
        const std::array<std::uint32_t,3> stale_continuation{19u,1u,1u};
        if(verify_geometry) {
            require(verify_journal && candidates<=geometry_capacity,
                "Geometry fixture requires a journal and bounded candidate domain");
            numerical.assign(geometry_capacity*10u,poison);
            context.upload(result_buffer,0u,numerical.data(),numerical.size()*4u);
            context.upload(continuation_buffer,0u,stale_continuation.data(),12u);
        }
        SourceSapDmaNative stream(context,addresses);
        stage.append(stream,addresses,order_address,contact_address,actor_address,
            route_address,prefix_address,schedule_address,args_address,candidates,
            edge_capacity,static_cast<std::uint32_t>(actors.size()));
        SourceScContactHistoryNativeStage::Snapshot snapshot{};
        if(verify_journal)
            snapshot=history.append_snapshot(stream,addresses,Phase::SnapshotSelected,
                schedule_address,edge_address,journal_address,witness_address,
                candidates,edge_capacity,0u,journal_args);
        if(verify_geometry)
            candidates_stage->append(stream,addresses,pose_address,geometry_address,
                route_address,schedule_address,result_address,edge_address,
                continuation_address,witness_address,0u,0u,candidates,
                static_cast<std::uint32_t>(poses.size()),edge_capacity,true,7u,args_address);
        stream.wait_at_fetch();
        std::array<std::uint32_t,12> args{};
        context.download(args_buffer,0u,args.data(),sizeof(args));
        context.download(selector_buffer,schedule_offset,actual.data(),schedule_bytes);
        const auto selected=actual[0];
        const auto x=SourceScContactHistoryNativeStage::selected_groups_x(
            context.device_info(),candidates);
        const auto expected_count=static_cast<std::uint32_t>(expected.size());
        const auto expected_groups=(expected_count*81u+127u)/128u;
        const std::array<std::uint32_t,12> expected_args{
            (expected_count+63u)/64u,1u,1u,
            std::min(expected_groups,x),std::max(1u,(expected_groups+x-1u)/x),1u,
            (expected_count+31u)/32u,1u,1u,(expected_count+127u)/128u,1u,1u};
        if(selected!=expected_count || args!=expected_args) {
            std::cerr<<"PCM refresh domain="<<candidates<<" journal="<<verify_journal
                <<" geometry="<<verify_geometry<<" selected="<<selected
                <<" expected="<<expected_count<<" indirect:";
            for(const auto word:args)std::cerr<<' '<<word;
            std::cerr<<" expected:";
            for(const auto word:expected_args)std::cerr<<' '<<word;
            std::cerr<<'\n';
            throw std::runtime_error("Device PCM refresh extent or dispatch dimensions differ from membership");
        }
        require(std::equal(expected.begin(),expected.end(),actual.begin()+1u) &&
                std::all_of(actual.begin()+1u+expected.size(),actual.end(),
                    [](auto edge){return edge==0xffffffffu;}),
            "Device PCM refresh lost source order or wrote outside its compact extent");
        std::vector<SourcePcmBoxPairNative> unchanged(routes.size());
        context.download(route_buffer,0u,unchanged.data(),route_bytes);
        if(verify_geometry) {
            context.download(result_buffer,0u,numerical.data(),numerical.size()*4u);
            std::array<std::uint32_t,3> continuation{};
            context.download(continuation_buffer,0u,continuation.data(),12u);
            require(continuation==stale_continuation,
                "Selected geometry modified continuation-owned dimensions");
            std::vector<std::uint32_t> produced(original_witnesses.size());
            context.download(witness_buffer,0u,produced.data(),witness_bytes);
            auto expected_routes=routes;
            // Compare the untouched manager ranges after replacing only the
            // selected records in the reference.
            auto expected_witnesses=original_witnesses;
            for(std::size_t i=0u;i<expected.size();++i) {
                const auto edge=expected[i];
                const auto& route=routes[edge];
                const auto flags=route.candidate_capacity;
                const bool plane=(flags&source_pcm_plane_bit)!=0u;
                const bool touching=!plane || route.second_element==0u;
                const auto prior=(flags&source_pcm_reset_cache_bit)
                    ?bool(flags&source_pcm_prior_touch_bit)
                    :bool(original_edges[std::size_t(edge)*60u+18u]&1u);
                const auto transition=touching?(prior?2u:1u):(prior?3u:0u);
                const std::uint32_t emitted=touching?1u:0u;
                const auto header=std::size_t(candidates)*8u+i*2u;
                require(numerical[i*8u]==emitted &&
                        numerical[i*8u+2u]==0u && numerical[i*8u+3u]==edge &&
                        numerical[header]==edge &&
                        ((numerical[header+1u]>>10u)&7u)==emitted &&
                        ((numerical[header+1u]>>13u)&3u)==transition,
                    "Indirect PCM generated an incorrect result or compact header");
                const auto witness=std::size_t(edge)*21u;
                require(produced[witness]==edge && produced[witness+1u]==numerical[header+1u],
                    "Indirect PCM header differs from resident witness");
                if(touching) {
                    const float separation=std::bit_cast<float>(produced[witness+8u]);
                    const float expected_separation=plane?-0.25f:-0.75f;
                    require(separation==expected_separation,
                        "Indirect PCM sphere witness differs from analytic geometry");
                }
                std::copy_n(produced.begin()+witness,21u,
                    expected_witnesses.begin()+witness);
                expected_routes[edge].candidate_capacity&=~(
                    source_pcm_reset_cache_bit|source_pcm_prior_touch_bit);
            }
            require(produced==expected_witnesses,
                "Indirect PCM modified an unselected manager witness");
            const auto untouched=[&](std::size_t first,std::size_t end) {
                return std::all_of(numerical.begin()+first,numerical.begin()+end,
                    [&](auto word){return word==poison;});
            };
            require(untouched(expected.size()*8u,std::size_t(candidates)*8u) &&
                    untouched(std::size_t(candidates)*8u+expected.size()*2u,numerical.size()),
                "Indirect PCM wrote outside its selected result/header prefix");
            require(std::memcmp(unchanged.data(),expected_routes.data(),route_bytes)==0,
                "Indirect PCM consumed an unrelated cache invalidation");
        }else require(std::memcmp(unchanged.data(),routes.data(),route_bytes)==0,
            "Refresh selection consumed a manager cache invalidation");
        if(verify_journal) {
            // Only the selection count and journal dimensions remain
            // live after numerical execution. Other launch arguments
            // and the manager order can be reused before rollback.
            std::fill(actual.begin()+1u,actual.end(),0xffffffffu);
            context.upload(selector_buffer,schedule_offset+4u,actual.data()+1u,order_bytes);
            constexpr std::array<std::uint32_t,6> overwritten_args{
                0u,0u,0u,0u,0u,0u};
            context.upload(args_buffer,0u,overwritten_args.data(),12u);
            context.upload(args_buffer,24u,overwritten_args.data(),24u);
            constexpr std::uint32_t changed=0xabcdef01u;
            std::vector<std::uint32_t> restored_edges(original_edges.size(),changed);
            std::vector<std::uint32_t> restored_witnesses(original_witnesses.size(),changed);
            if(!verify_geometry) {
                context.upload(edge_buffer,0u,restored_edges.data(),edge_bytes);
                context.upload(witness_buffer,0u,restored_witnesses.data(),witness_bytes);
            }
            history.append_restore(stream,addresses,snapshot,
                edge_address,journal_address,witness_address);
            stream.wait_at_fetch();
            context.download(edge_buffer,0u,restored_edges.data(),edge_bytes);
            context.download(witness_buffer,0u,restored_witnesses.data(),witness_bytes);
            if(verify_geometry) {
                require(restored_edges==original_edges && restored_witnesses==original_witnesses,
                    "Rejected indirect geometry did not restore the committed contact history");
                return selected;
            }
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
    if(!geometry_only) {
        // Mixed ownership: both awake and reset-marked dormant CPU Gu
        // managers must be excluded despite their stale route words.
        const auto host_dormant=order[0],host_awake=order[1];
        contacts[host_dormant].kind=contacts[host_awake].kind=0u;
        context.upload(contact_buffer,0u,contacts.data(),contact_bytes);
        const auto first=run(count,true);
        contacts[host_dormant].kind=contacts[host_awake].kind=native::gpu_dy_candidate_pcm_bit;
        context.upload(contact_buffer,0u,contacts.data(),contact_bytes);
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
    }else {
        // Drive the actual numerical producer from selection and snapshot in
        // one ordered queue, with a partial final 64-lane group.
        actors[0]=live|dynamic|sleeping;
        actors[2]=live|dynamic|active;
        for(std::uint32_t i=0u;i<geometry_capacity;++i) {
            const auto edge=order[i];
            contacts[edge]={i%3u==0u?0u:2u,1u,native::gpu_dy_candidate_pcm_bit};
            routes[edge]={0u,i%2u,0u,source_pcm_plane_bit};
        }
        const auto finite_edge=order[0];
        contacts[finite_edge]={2u,0u,native::gpu_dy_candidate_pcm_bit};
        routes[finite_edge]={0u,1u,0u,1u|source_pcm_reset_cache_bit};
        const auto host_edge=order[1];
        contacts[host_edge].kind=0u;
        routes[host_edge].candidate_capacity|=source_pcm_reset_cache_bit|source_pcm_prior_touch_bit;
        context.upload(contact_buffer,0u,contacts.data(),contact_bytes);
        require(run(geometry_capacity,true,true)==91u,
            "Mixed activity did not execute the expected compact geometry domain");
        actors[2]=live|dynamic|sleeping;
        routes[finite_edge].candidate_capacity&=~source_pcm_reset_cache_bit;
        require(run(geometry_capacity,true,true)==0u,
            "Dormant geometry dispatched stale work");
        routes[finite_edge].candidate_capacity|=source_pcm_reset_cache_bit;
        require(run(geometry_capacity,true,true)==1u,
            "Dormant invalidation did not execute its finite geometry");
    }
    for(const auto address:{order_address,contact_address,actor_address,route_address,
            prefix_address,schedule_address,args_address,edge_address,witness_address,
            journal_address,pose_address,geometry_address,result_address,
            continuation_address})addresses.unregister_slice(address);
    for(const auto buffer:{order_buffer,contact_buffer,actor_buffer,route_buffer,
            selector_buffer,args_buffer,edge_buffer,witness_buffer,
            pose_buffer,geometry_buffer,result_buffer,
            continuation_buffer})context.destroy_buffer(buffer);
}
}

int main(int argc,char** argv) {
    try {
        require(argc==3 || argc==4,"Expected refresh/history shaders and optional candidate shader");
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
        verify(context,load(argv[1]),load(argv[2]),
            argc==4?std::optional<ShaderBinary>{load(argv[3])}:std::nullopt);
        std::cout<<"Source PCM device refresh selection PASS\n";
        return 0;
    }catch(const std::exception& error) {
        std::cerr<<"Source PCM device refresh selection FAILED: "<<error.what()<<'\n';
        return 1;
    }
}
