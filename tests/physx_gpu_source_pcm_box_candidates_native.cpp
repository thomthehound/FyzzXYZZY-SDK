// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0
#include "fyzzxyzzy/compute.h"
#include "native/scene.h"
#include "physx_gpu/source_sc_box_transform_bounds_native.h"
#include "physx_gpu/source_pcm_box_candidates_native.h"
#include "physx_gpu/source_pcm_sparse_epa_native.h"
#include "physx_gpu/source_pcm_epa_native.h"
#include "physx_gpu/source_pcm_sc_contact_stream_native.h"
#include "physx_gpu/source_sc_contact_history_native.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <vector>

namespace {
using namespace fyzz::compute;
using namespace fyzz::physx_gpu;

void require(bool ok,const char* message) {
    if(!ok)throw std::runtime_error(message);
}
ShaderBinary shader(const char* name) {
    std::ifstream file(name,std::ios::binary);
    require(bool(file),"Missing source PCM GPU shader");
    ShaderBinary result;
#ifdef FYZZXYZZY_TEST_D3D12
    result.format=ShaderFormat::Dxil;
#else
    result.format=ShaderFormat::Spirv;
#endif
    result.bytes.assign(std::istreambuf_iterator<char>{file},
                        std::istreambuf_iterator<char>{});
    require(!result.bytes.empty(),"Empty source PCM GPU shader");
    return result;
}
void verify(Context& context,const char* transform_shader,
            const char* candidate_shader,const char* compact_shader,
            const char* gjk_shader,const char* epa_shader,
            const char* gjk_reduce_shader,const char* gjk_publish_shader,
            const char* epa_reset_shader,const char* journal_shader) {
    // Exercise every contact lane with byte-exact IEEE float preservation.
    SourcePcmGpuContactStreamNative fixture{};
    fixture.edge_handle=197u;
    fixture.packed_counts=4u|(4u<<6u)|(1u<<9u)|(4u<<10u)|
        (1u<<13u);
    fixture.normal[0]=0.25f;
    fixture.normal[1]=-0.5f;
    fixture.normal[2]=0.75f;
    for(std::size_t i=0u;i<4u;++i) {
        fixture.contacts[i].position[0]=float(i)+0.125f;
        fixture.contacts[i].position[1]=-float(i)-0.25f;
        fixture.contacts[i].position[2]=float(i)*0.5f;
        fixture.contacts[i].separation=-0.375f*float(i+1u);
    }
    fyzz::native::GpuPcmBoxResult unpacked{};
    std::memcpy(&unpacked,&fixture,sizeof(fixture));
    require(unpacked.edge==197u && unpacked.cached_count()==4u &&
            unpacked.status()==0u && unpacked.count()==4u &&
            unpacked.selected_and_regenerated()==0x80000004u &&
            unpacked.touch_transition()==fyzz::native::GpuPcmTouchTransition::Found &&
            std::memcmp(&unpacked.normal,fixture.normal,
                        sizeof(unpacked.normal))==0 &&
            std::memcmp(unpacked.points.data(),fixture.contacts,
                        sizeof(fixture.contacts))==0,
            "Packed GPU PCM record changed a full four-witness Gu manifold");
    // An invalid source manager must remain rejectable after counter
    // saturation; never turn an out-of-range count into a valid witness.
    fixture.packed_counts=7u|(1u<<3u)|(7u<<6u)|(1u<<9u)|(7u<<10u)|
        (3u<<13u);
    fyzz::native::GpuPcmBoxResult invalid_stream{};
    std::memcpy(&invalid_stream,&fixture,sizeof(fixture));
    require(invalid_stream.edge==197u && invalid_stream.cached_count()==7u &&
            invalid_stream.status()==1u && invalid_stream.count()==7u &&
            invalid_stream.selected_and_regenerated()==0x80000007u &&
            invalid_stream.touch_transition()==fyzz::native::GpuPcmTouchTransition::Lost,
            "Packed PCM counters hid an invalid Sc source manager");
    constexpr float z=0.3826834323650898f;
    constexpr float w=0.9238795325112867f;
    std::array<SourceScBoxTransformInputNative,12> boxes{{
        {1u,{0.f,0.f,0.f},{0.f,0.f,0.f,1.f},{1.f,2.f,3.f},0.2f},
        {6u,{1.25f,0.1f,0.f},{0.f,0.f,z,w},{1.f,1.5f,2.5f},0.3f},
        {31u,{30.f,0.f,0.f},{0.f,0.f,0.f,1.f},{1.f,2.f,2.f},0.1f},
        {12u,{0.3f,0.4f,2.f},{z,0.f,0.f,w},{1.f,1.f,1.f},0.125f},
        {9u,{0.f,1.1f,-1.f},{0.f,z,0.f,w},{0.75f,1.7f,0.5f},0.15f},
        {20u,{-0.1f,-0.2f,0.75f},{0.f,0.f,0.707106781f,0.707106781f},
         {2.f,0.45f,0.8f},0.35f},
        {}
    }};
    struct PairCase {
        std::uint32_t first_element,second_element,edge_handle;
        std::uint32_t geometry_policy=0u,candidate_capacity=0u;
    };
    constexpr std::size_t base_pairs=6u*5u;
    std::array<PairCase,base_pairs+7u> pairs{};
    constexpr std::array<std::uint32_t,6> ids{1u,6u,31u,12u,9u,20u};
    std::size_t index=0u;
    for(const auto a:ids)
        for(const auto b:ids)
            if(a!=b) {
                const auto edge=17u+static_cast<std::uint32_t>(index)*13u;
                pairs[index++]={a,b,edge};
            }
    // Find a genuine source PCM batch of 5+ ordered witnesses; unlike
    // fixed 2-4 candidate fixtures, this exercises swap-last reduction.
    bool found_large_batch=false;
    for(unsigned a=1u;a<=8u && !found_large_batch;++a)
        for(unsigned b=1u;b<=8u && !found_large_batch;++b) {
            const float az=0.15f*static_cast<float>(a);
            const float ax=0.11f*static_cast<float>(b);
            const float sx=std::sin(ax*0.5f),cx=std::cos(ax*0.5f);
            const float sz=std::sin(az*0.5f),cz=std::cos(az*0.5f);
            const std::array<float,4> q{cz*sx,sz*sx,sz*cx,cz*cx};
            const auto trial=SourceScBoxTransformInputNative{
                2u,{0.3f,0.25f,0.35f},{q[0],q[1],q[2],q[3]},
                {1.2f,1.4f,1.1f},0.15f};
            std::array<fyzz::native::PcmContactCandidate,64> witness{};
            std::size_t n=0;
            const auto source_vec=[](const float v[3]) {
                return fyzz::Vec3{v[0],v[1],v[2]};
            };
            const auto source_quat=[](const float v[4]) {
                return fyzz::Quat{v[0],v[1],v[2],v[3]};
            };
            const bool overlap=fyzz::native::source_pcm_box_box_candidates(
                source_vec(boxes[0].half_extents),
                source_vec(boxes[0].position),
                source_quat(boxes[0].orientation),
                source_vec(trial.half_extents),source_vec(trial.position),
                source_quat(trial.orientation),
                boxes[0].contact_distance+trial.contact_distance,witness,n);
            if(overlap && n>4u) {
                boxes[6]=trial;
                found_large_batch=true;
            }
        }
    require(found_large_batch,"Source PCM test needs a multi-contact reduction fixture");
    // A source-selected edge/corner case: SAT admits the pair, face clipping
    // emits no witness, and GJK must produce a positive-distance contact.
    constexpr float angle=0.125f;
    const float sh=std::sin(angle*0.5f),ch=std::cos(angle*0.5f);
    const SourceScBoxTransformInputNative gjk_box{
        3u,{1.0f,2.2f,3.3f},{ch*sh,sh*sh,sh*ch,ch*ch},
        {0.2f,0.2f,1.5f},0.2f};
    const auto gjk_vec=[](const float v[3]) {
        return fyzz::Vec3{v[0],v[1],v[2]};
    };
    const auto gjk_quat=[](const float v[4]) {
        return fyzz::Quat{v[0],v[1],v[2],v[3]};
    };
    std::array<fyzz::native::PcmContactCandidate,64> gjk_candidates{};
    std::size_t gjk_count=0u;
    const auto gjk_distance=boxes[0].contact_distance+gjk_box.contact_distance;
    require(fyzz::native::source_pcm_box_box_candidates(
                gjk_vec(boxes[0].half_extents),gjk_vec(boxes[0].position),
                gjk_quat(boxes[0].orientation),
                gjk_vec(gjk_box.half_extents),gjk_vec(gjk_box.position),
                gjk_quat(gjk_box.orientation),gjk_distance,
                gjk_candidates,gjk_count) && gjk_count==0u,
            "Source edge/corner fixture must require GJK");
    fyzz::native::PcmContactCandidate gjk_expected{};
    require(fyzz::native::source_pcm_box_box_gjk_epa(
                gjk_vec(boxes[0].half_extents),gjk_vec(boxes[0].position),
                gjk_quat(boxes[0].orientation),
                gjk_vec(gjk_box.half_extents),gjk_vec(gjk_box.position),
                gjk_quat(gjk_box.orientation),gjk_distance,
                gjk_expected,nullptr) &&
            gjk_expected.separation>0.0001f,
            "Source edge/corner fixture must produce a positive-gap contact");
    boxes[7]=gjk_box;
    pairs[index++]={1u,2u,504u};
    pairs[index++]={1u,3u,506u};
    // The same support contact must retain its local witnesses after
    // translation across the FP32 exponent boundary.
    boxes[8]={4u,{0.f,-0.25f,0.f},{0.f,0.f,0.f,1.f},{0.55f,0.25f,0.55f},0.02f};
    boxes[9]={5u,{0.f,0.48f,0.f},{0.f,0.f,0.f,1.f},{0.4f,0.5f,0.4f},0.02f};
    boxes[10]=boxes[8];
    boxes[10].element_index=7u;
    boxes[10].position[0]=4096.25f;
    boxes[11]=boxes[9];
    boxes[11].element_index=8u;
    boxes[11].position[0]=4096.25f;
    pairs[index++]={4u,5u,507u};
    pairs[index++]={7u,8u,508u};
    pairs[index++]={31u,31u,505u};
    pairs[index++]={1u,6u,source_pcm_refresh_edge_mask};
    pairs[index++]={1u,6u,710u};
    require(index==pairs.size(),"Source PCM pair fixture size mismatch");
    constexpr std::uint32_t per_pair=16u;
    for(std::uint32_t i=0u;i<pairs.size();++i) {
        pairs[i].candidate_capacity=i==pairs.size()-1u?1u:per_pair;
    }
    constexpr std::uint32_t capacity=32u;
    std::array<SourcePcmBoxPairResultNative,pairs.size()> results{};
    constexpr std::uint32_t edge_capacity=768u;
    std::vector<SourcePcmScEdgeCacheNative> edge_caches(edge_capacity);
    const std::size_t input_offset=4u;
    const std::size_t bounds_offset=input_offset+sizeof(boxes)+12u;
    const std::size_t transform_offset=bounds_offset+capacity*24u+4u;
    const std::size_t geometry_offset=transform_offset+capacity*32u+4u;
    const std::size_t pair_offset=geometry_offset+capacity*64u+4u;
    const std::size_t schedule_offset=pair_offset+source_pcm_route_bytes(edge_capacity)+4u;
    const std::size_t result_offset=schedule_offset+pairs.size()*4u+4u;
    const std::size_t result_bytes=sizeof(results)+pairs.size()*8u;
    const std::size_t edge_offset=result_offset+result_bytes+4u;
    const std::size_t work_offset=
        edge_offset+edge_caches.size()*sizeof(edge_caches[0])+16u;
    const std::size_t output_offset=work_offset+(pairs.size()+1u)*4u+16u;
    std::vector<fyzz::native::GpuPcmBoxResult> published(pairs.size());
    const auto root=context.create_buffer(
        output_offset+std::size_t(edge_capacity)*84u+16u);
    const auto args_buffer=context.create_buffer(16u,MemoryPlacement::DeviceLocal);
    const auto selected_buffer=context.create_buffer(4u);
    const auto selected_args_buffer=context.create_buffer(24u,MemoryPlacement::DeviceLocal);
    const auto upload_routes=[&](std::span<const PairCase> records) {
        std::vector<std::uint32_t> routed(source_pcm_route_bytes(edge_capacity)/4u);
        std::vector<std::uint32_t> scheduled(pairs.size());
        for(std::uint32_t i=0;i<records.size();++i) {
            const auto& item=records[i];
            const auto edge=item.edge_handle;
            if(edge<edge_capacity) {
                const SourcePcmBoxPairNative route{item.first_element,
                    item.second_element,item.geometry_policy,item.candidate_capacity&~source_pcm_host_gu_bit};
                std::memcpy(routed.data()+std::size_t(edge)*4u,&route,sizeof(route));
            }
            scheduled[i]=edge|(item.candidate_capacity&source_pcm_host_gu_bit);
        }
        context.upload(root,pair_offset,routed.data(),routed.size()*4u);
        context.upload(root,schedule_offset,scheduled.data(),scheduled.size()*4u);
    };
    context.upload(root,input_offset,boxes.data(),sizeof(boxes));
    upload_routes(pairs);
    context.upload(root,edge_offset,edge_caches.data(),
                   edge_caches.size()*sizeof(edge_caches[0]));
    CudaDeviceAddressMap addresses;
    const auto inputs=addresses.register_slice(root,input_offset,sizeof(boxes));
    const auto bounds=addresses.register_slice(root,bounds_offset,capacity*24u);
    const auto transforms=addresses.register_slice(root,transform_offset,capacity*32u);
    const auto geometry=addresses.register_slice(root,geometry_offset,capacity*64u);
    const auto pair_data=addresses.register_slice(root,pair_offset,source_pcm_route_bytes(edge_capacity));
    const auto schedule_data=addresses.register_slice(root,schedule_offset,pairs.size()*4u);
    const auto result_data=addresses.register_slice(root,result_offset,result_bytes);
    const auto edge_data=addresses.register_slice(
        root,edge_offset,edge_caches.size()*sizeof(edge_caches[0]));
    const auto work_data=addresses.register_slice(
        root,work_offset,(pairs.size()+1u)*4u);
    const auto output_data=addresses.register_slice(
        root,output_offset,std::size_t(edge_capacity)*84u);
    const auto args_data=addresses.register_slice(args_buffer,0u,12u);
    const auto selected_count=addresses.register_slice(selected_buffer,0u,4u);
    const auto selected_args=addresses.register_slice(selected_args_buffer,0u,24u);
    const auto release_allocations=[&] {
    addresses.unregister_slice(selected_args);
    addresses.unregister_slice(selected_count);
    addresses.unregister_slice(args_data);
    addresses.unregister_slice(output_data);
    addresses.unregister_slice(work_data);
    addresses.unregister_slice(edge_data);
    addresses.unregister_slice(result_data);
    addresses.unregister_slice(schedule_data);
    addresses.unregister_slice(pair_data);
    addresses.unregister_slice(geometry);
    addresses.unregister_slice(transforms);
    addresses.unregister_slice(bounds);
    addresses.unregister_slice(inputs);
    require(addresses.live_allocations()==0u,
            "Source PCM GPU candidate fixture leaked address mappings");
    context.destroy_buffer(selected_args_buffer);
    context.destroy_buffer(selected_buffer);
    context.destroy_buffer(args_buffer);
    context.destroy_buffer(root);
    };
    const auto download_publication=[&](std::size_t count) {
        std::vector<std::array<std::uint32_t,2>> headers(count);
        context.download(root,result_offset+count*sizeof(results[0]),
                         headers.data(),count*sizeof(headers[0]));
        for(std::size_t i=0u;i<count;++i) {
            const auto edge=headers[i][0];
            if(edge<edge_capacity) {
                context.download(root,output_offset+std::size_t(edge)*84u,
                                 &published[i],sizeof(published[i]));
                require(headers[i][0]==published[i].edge &&
                        headers[i][1]==published[i].packed_counts,
                        "Compact PCM classification disagrees with its world witness");
            }else {
                published[i]={};
                published[i].edge=edge;
                published[i].packed_counts=headers[i][1];
            }
        }
    };
    require(sizeof(published[0])==84u &&
            sizeof(published[0])==sizeof(SourcePcmGpuContactStreamNative),
            "Source PCM host record does not share the device ABI");
    SourceScBoxTransformBoundsNativeStage producer(
        context,shader(transform_shader));
    SourcePcmBoxCandidatesNativeStage pcm(context,shader(candidate_shader));
    SourcePcmSparseEpaNativeStage sparse(
        context,shader(compact_shader),3u,shader(epa_reset_shader));
    SourcePcmSparseEpaNativeStage epa_pending(
        context,shader(compact_shader),4u,shader(epa_reset_shader));
#ifdef FYZZXYZZY_TEST_D3D12
    constexpr bool staged_gjk=true;
#else
    constexpr bool staged_gjk=false;
#endif
    SourcePcmEpaNativeStage gjk(
        context,shader(gjk_shader),false,true,false,staged_gjk);
    std::optional<SourcePcmEpaNativeStage> gjk_reduce,gjk_publish;
    if(staged_gjk) {
        gjk_reduce.emplace(context,shader(gjk_reduce_shader),false,true,false,true);
        gjk_publish.emplace(context,shader(gjk_publish_shader),false,true,true,true);
    }
    SourcePcmEpaNativeStage epa(context,shader(epa_shader));
    const auto append_gjk_stage=[&](SourceSapDmaNative& stream,
                                    const SourcePcmEpaNativeStage& stage,
                                    std::uint32_t pass,bool selected=false) {
        stage.append(stream,addresses,transforms,geometry,pair_data,result_data,
            edge_data,work_data,args_data,output_data,
            transforms,0u,
            static_cast<std::uint32_t>(pairs.size()),capacity,
            edge_capacity,
            0u,0u,0u,0u,pass,static_cast<std::uint32_t>(pairs.size()),0u,
            selected && !staged_gjk?selected_count:0u,
            selected && !staged_gjk?selected_args:0u);
    };
    const auto append_gjk=[&](SourceSapDmaNative& stream,bool selected=false) {
        if(staged_gjk) {
            for(std::uint32_t pass=0u;pass<32u;++pass) {
                append_gjk_stage(stream,gjk,pass);
                append_gjk_stage(stream,*gjk_reduce,pass);
            }
            append_gjk_stage(stream,gjk,32u);
            append_gjk_stage(stream,*gjk_publish,32u);
        }else append_gjk_stage(stream,gjk,0u,selected);
    };
    std::clog<<"PCM fixture: pipelines initialized\n"<<std::flush;
    {
        SourceSapDmaNative stream(context,addresses);
        producer.append(stream,addresses,inputs,bounds,transforms,geometry,
                        inputs,0u,
                        static_cast<std::uint32_t>(boxes.size()),capacity);
        pcm.append(stream,addresses,transforms,geometry,pair_data,schedule_data,
                   result_data,edge_data,args_data,output_data,
                   transforms,0u,
                   static_cast<std::uint32_t>(pairs.size()),capacity,
                   edge_capacity,true);
        sparse.append(stream,addresses,result_data,work_data,args_data,
                      static_cast<std::uint32_t>(pairs.size()));
        stream.wait_at_fetch();
        require(stream.submission_stats().command_batches==1u,
                "Source PCM candidate and sparse EPA stages split the source stream batch");
    }
    std::clog<<"PCM fixture: candidate stage completed\n"<<std::flush;
    context.download(root,result_offset,results.data(),sizeof(results));
    context.download(root,edge_offset,edge_caches.data(),
                     edge_caches.size()*sizeof(edge_caches[0]));
    download_publication(pairs.size());
    for(std::size_t i=0;i<pairs.size();++i) {
        require(published[i].edge==results[i].edge_handle &&
                published[i].status()==results[i].status,
                "Candidate owner failed Sc contact publication");
        if(results[i].status==0u)
            require(published[i].count()<=published[i].cached_count() &&
                    published[i].cached_count()<=4u,
                    "Candidate owner emitted invalid Sc contact count");
    }
    std::array<SourceScBoxTransformInputNative,capacity> by_id{};
    for(const auto& box:boxes)by_id[box.element_index]=box;
    const auto near=[](float a,float b) {return std::abs(a-b)<0.001f;};
    const auto vec=[](const float x[3]) {
        return fyzz::Vec3{x[0],x[1],x[2]};
    };
    const auto quat=[](const float x[4]) {
        return fyzz::Quat{x[0],x[1],x[2],x[3]};
    };
    // The actual source PCM results, not synthetic pair flags, generate
    // the sparse EPA worklist and native indirect dispatch dimensions.
    std::array<std::uint32_t,3> indirect{};
    std::vector<std::uint32_t> work(pairs.size()+1u);
    context.download(args_buffer,0u,indirect.data(),sizeof(indirect));
    const std::array<std::uint32_t,3> empty_indirect{0u,1u,1u};
    // Standalone synthetic worklists initialize the same argument record
    // that the production PCM candidates initialize on device.
    const auto seed_compaction=[&] {
        context.upload(args_buffer,0u,
                       empty_indirect.data(),sizeof(empty_indirect));
    };
    context.download(root,work_offset,work.data(),work.size()*4u);
    const auto verify_work=[&](const auto& source_results) {
        const auto expected=std::count_if(
            source_results.begin(),source_results.end(),
            [](const auto& result){return result.status==3u;});
        if(indirect[0]!=(expected+31u)/32u ||
           indirect[1]!=1u || indirect[2]!=1u || work[0]!=expected)
            throw std::runtime_error(
                "GPU sparse EPA indirect count differs from admitted PCM results");
        std::vector<std::uint8_t> seen(pairs.size());
        for(std::size_t i=0;i<expected;++i) {
            const auto index=work[i+1u];
            require(index<pairs.size() && !seen[index] &&
                    source_results[index].status==3u,
                    "GPU sparse GJK queue lost or duplicated an Sc edge");
            seen[index]=1u;
        }
    };
    // Actual GPU PCM classification is the authority for admission.
    verify_work(results);
    // Exercise nonempty compaction even when this fixture's normal PCM
    // cases produce no EPA admissions. These injected statuses test only
    // work-queue indexing and do not represent generated contacts.
    auto admitted_results=results;
    admitted_results[1].status=3u;
    admitted_results[12].status=3u;
    admitted_results[27].status=3u;
    context.upload(root,result_offset,admitted_results.data(),
                   sizeof(admitted_results));
    {
        seed_compaction();
        SourceSapDmaNative stream(context,addresses);
        sparse.append(stream,addresses,result_data,work_data,args_data,
                      static_cast<std::uint32_t>(pairs.size()));
        stream.wait_at_fetch();
    }
    context.download(args_buffer,0u,indirect.data(),sizeof(indirect));
    context.download(root,work_offset,work.data(),work.size()*4u);
    verify_work(admitted_results);
    // Thirty-five pending pairs must launch two 32-lane groups without
    // duplicating or omitting the partially occupied final group.
    auto dense_results=results;
    for(auto& result:dense_results)result.status=3u;
    context.upload(root,result_offset,dense_results.data(),sizeof(dense_results));
    {
        seed_compaction();
        SourceSapDmaNative stream(context,addresses);
        sparse.append(stream,addresses,result_data,work_data,args_data,
                      static_cast<std::uint32_t>(pairs.size()));
        stream.wait_at_fetch();
    }
    context.download(args_buffer,0u,indirect.data(),sizeof(indirect));
    context.download(root,work_offset,work.data(),work.size()*4u);
    verify_work(dense_results);
    require(indirect[0]==2u,
            "Dense GJK worklist did not use two full-width indirect groups");
    // Empty Sc streams have no EPA consumer or GPU reset dispatch.
    const auto prior_indirect=indirect;
    {
        SourceSapDmaNative stream(context,addresses);
        sparse.append(stream,addresses,0u,0u,args_data,0u);
        stream.wait_at_fetch();
        require(stream.submission_stats().command_batches==0u,
                "Empty Sc EPA stream submitted an unnecessary GPU dispatch");
    }
    context.download(args_buffer,0u,indirect.data(),sizeof(indirect));
    require(indirect==prior_indirect,
            "Empty Sc pair stream modified unconsumed EPA arguments");
    auto resolved_results=results;
    for(auto& result:resolved_results)
        if(result.status==3u)result.status=0u;
    context.upload(root,result_offset,resolved_results.data(),
                   sizeof(resolved_results));
    {
        seed_compaction();
        SourceSapDmaNative stream(context,addresses);
        sparse.append(stream,addresses,result_data,work_data,args_data,
                      static_cast<std::uint32_t>(pairs.size()));
        stream.wait_at_fetch();
    }
    context.download(args_buffer,0u,indirect.data(),sizeof(indirect));
    require(indirect==std::array<std::uint32_t,3>{0u,1u,1u},
            "Sparse EPA GPU reset retained stale pending work");
    std::clog<<"PCM fixture: sparse compaction verified\n"<<std::flush;

    // Validate compaction against the original admission state, then
    // resolve exactly that state through sparse GJK and EPA before
    // comparing the final contacts with native Gu.
    context.upload(root,result_offset,results.data(),sizeof(results));
    const auto initial_admissions=results;
    {
        seed_compaction();
        SourceSapDmaNative stream(context,addresses);
        sparse.append(stream,addresses,result_data,work_data,args_data,
                      static_cast<std::uint32_t>(pairs.size()));
        stream.wait_at_fetch();
    }
    context.download(args_buffer,0u,indirect.data(),sizeof(indirect));
    context.download(root,work_offset,work.data(),work.size()*4u);
    verify_work(initial_admissions);
    std::clog<<"PCM fixture: initial sparse worklist count="
             <<work[0]<<"\n"<<std::flush;

    {
        if(!staged_gjk)seed_compaction();
        SourceSapDmaNative stream(context,addresses);
        append_gjk(stream);
        stream.wait_at_fetch();
    }
    context.download(root,result_offset,results.data(),sizeof(results));
    for(std::size_t k=0;k<work[0];++k) {
        const auto index=work[k+1u];
        std::clog<<"PCM fixture: sparse GJK pair="<<index
                 <<" before="<<initial_admissions[index].status
                 <<" after="<<results[index].status
                 <<" count="<<results[index].candidate_count
                 <<" progress="<<results[index].selected_indices
                 <<"\n"<<std::flush;
    }
    std::clog<<"PCM fixture: initial sparse GJK complete, EPA pending="
             <<std::count_if(results.begin(),results.end(),
                 [](const auto& result){return result.status==4u;})
             <<"\n"<<std::flush;
    const auto expected_epa_count=std::count_if(results.begin(),results.end(),
        [](const auto& entry){return entry.status==4u;});
    if(staged_gjk) {
        SourceSapDmaNative stream(context,addresses);
        epa_pending.append(stream,addresses,result_data,work_data,
                           args_data,static_cast<std::uint32_t>(pairs.size()));
        stream.wait_at_fetch();
    }
    context.download(args_buffer,0u,indirect.data(),sizeof(indirect));
    require(indirect[0]==expected_epa_count &&
            indirect[1]==1u && indirect[2]==1u,
            "Post-GJK GPU EPA worklist retained stale admissions");
    context.download(root,work_offset,work.data(),work.size()*4u);
    std::vector<bool> epa_seen(pairs.size());
    for(std::size_t k=0u;k<indirect[0];++k) {
        const auto i=work[k];
        require(i<pairs.size() && results[i].status==4u && !epa_seen[i],
                "GPU EPA worklist lost unique penetration admission");
        epa_seen[i]=true;
    }
    std::clog<<"PCM fixture: post-GJK EPA worklist count="
             <<indirect[0]<<"\n"<<std::flush;
    if(std::getenv("FYZZXYZZY_PCM_EPA_WORKLIST_ONLY")) {
        release_allocations();
        return;
    }
    {
        SourceSapDmaNative stream(context,addresses);
        epa.append(stream,addresses,transforms,geometry,pair_data,result_data,
                   edge_data,work_data,args_data,output_data,
                   transforms,0u,
                   static_cast<std::uint32_t>(pairs.size()),capacity,
                   edge_capacity,0u,0u,0u,0u,0u,
                   static_cast<std::uint32_t>(pairs.size()));
        stream.wait_at_fetch();
    }
    std::clog<<"PCM fixture: initial sparse EPA complete\n"<<std::flush;
    if(std::getenv("FYZZXYZZY_PCM_EPA_EMPTY_DISPATCH_PROBE")) {
        require(indirect[0]==0u,
                "EPA empty dispatch test requires no pending penetration pairs");
        const auto previous=results[work[0]].selected_indices;
        context.download(root,result_offset,results.data(),sizeof(results));
        require(results[work[0]].selected_indices==previous,
                "Empty EPA dispatch unexpectedly executed work");
        release_allocations();
        return;
    }
    context.download(root,result_offset,results.data(),sizeof(results));
    context.download(root,edge_offset,edge_caches.data(),
                     edge_caches.size()*sizeof(edge_caches[0]));
    download_publication(pairs.size());

    std::uint32_t generated=0u,reduced_batches=0u;
    for(std::size_t i=0;i<pairs.size();++i) {
        require(results[i].edge_handle==pairs[i].edge_handle &&
                results[i].face_publication_pending==0u,
                "Source PCM GPU candidate lost original Sc edge identity");
        if(pairs[i].first_element==pairs[i].second_element ||
           pairs[i].edge_handle==source_pcm_refresh_edge_mask) {
            require(results[i].status==1u,
                    "Source PCM GPU admitted a retired/invalid pair");
            continue;
        }
        const auto& a=by_id[pairs[i].first_element];
        const auto& b=by_id[pairs[i].second_element];
        std::array<fyzz::native::PcmContactCandidate,64> expected{};
        std::size_t count=0u;
        const bool overlap=fyzz::native::source_pcm_box_box_candidates(
            vec(a.half_extents),vec(a.position),quat(a.orientation),
            vec(b.half_extents),vec(b.position),quat(b.orientation),
            a.contact_distance+b.contact_distance,expected,count);
        const bool needs_gjk=overlap && count==0u;
        if(!needs_gjk)
            require(results[i].overlapping==static_cast<std::uint32_t>(overlap),
                    "Source PCM GPU SAT diverged from source separation");
        if(i==pairs.size()-1u) {
            require(count>1u && results[i].status==2u,
                    "Source PCM GPU did not report a bounded candidate overflow");
            continue;
        }
        if(results[i].status!=0u || results[i].candidate_count!=count) {
            std::cerr<<"PCM count mismatch pair "<<i<<" elements ("
                     <<pairs[i].first_element<<","<<pairs[i].second_element
                     <<") source="<<count<<" gpu="<<results[i].candidate_count
                     <<" status="<<results[i].status
                     <<" overlap="<<results[i].overlapping<<std::endl;
            for(std::size_t k=0;k<edge_caches[pairs[i].edge_handle].count && k<4u;++k) {
                const auto& witness=edge_caches[pairs[i].edge_handle].contacts[k];
                std::cerr<<"  GPU "<<k<<" A="<<witness.local_a[0]<<","
                         <<witness.local_a[1]<<","<<witness.local_a[2]
                         <<" B="<<witness.local_b[0]<<","<<witness.local_b[1]
                         <<","<<witness.local_b[2]
                         <<" normal="<<witness.normal_b[0]<<","
                         <<witness.normal_b[1]<<","<<witness.normal_b[2]
                         <<" separation="<<witness.separation<<std::endl;
            }
            for(std::size_t k=0;k<count;++k) {
                const auto& witness=expected[k];
                std::cerr<<"  CPU "<<k<<" A="<<witness.local_a.x<<","
                         <<witness.local_a.y<<","<<witness.local_a.z
                         <<" B="<<witness.local_b.x<<","<<witness.local_b.y
                         <<","<<witness.local_b.z
                         <<" normal="<<witness.normal_b.x<<","
                         <<witness.normal_b.y<<","<<witness.normal_b.z
                         <<" separation="<<witness.separation<<std::endl;
            }
        }
        require(results[i].regenerated==1u,
                "Source PCM GPU initial frame bypassed regeneration");
        if(!needs_gjk) {
            require(results[i].status==0u &&
                    results[i].candidate_count==count,
                    "Source PCM GPU candidate count differs from source");
        }else {
            fyzz::native::PcmContactCandidate gjk_reference{};
            const bool source_contact=fyzz::native::source_pcm_box_box_gjk_epa(
                vec(a.half_extents),vec(a.position),quat(a.orientation),
                vec(b.half_extents),vec(b.position),quat(b.orientation),
                a.contact_distance+b.contact_distance,gjk_reference,nullptr);
            require(results[i].status==0u || results[i].status==3u,
                    "GPU PCM returned an invalid GJK continuation status");
            if(source_contact && gjk_reference.separation>0.0001f &&
               !(results[i].status==0u &&
                 results[i].candidate_count==1u))
                throw std::runtime_error(
                    "GPU GJK positive-gap mismatch pair="+
                    std::to_string(i)+" elements="+
                    std::to_string(pairs[i].first_element)+","+
                    std::to_string(pairs[i].second_element)+
                    " cpu_gap="+std::to_string(gjk_reference.separation)+
                    " gpu_status="+std::to_string(results[i].status)+
                    " gpu_count="+std::to_string(results[i].candidate_count)+
                    " gpu_overlap="+std::to_string(results[i].overlapping));
            if(results[i].status==3u) {
                require(results[i].candidate_count==0u &&
                        results[i].overlapping==1u &&
                        edge_caches[pairs[i].edge_handle].needs_gjk==1u,
                        "GPU PCM lost its pending EPA continuation");
            }else if(results[i].candidate_count==0u) {
                require(!source_contact && results[i].overlapping==0u,
                        "GPU GJK reported no contact against source");
            }else {
                const auto& witness=edge_caches[pairs[i].edge_handle].contacts[0];
                require(results[i].candidate_count==1u &&
                        results[i].overlapping==1u &&
                        source_contact && gjk_reference.separation>0.f &&
                        near(witness.local_a[0],gjk_reference.local_a.x) &&
                        near(witness.local_a[1],gjk_reference.local_a.y) &&
                        near(witness.local_a[2],gjk_reference.local_a.z) &&
                        near(witness.local_b[0],gjk_reference.local_b.x) &&
                        near(witness.local_b[1],gjk_reference.local_b.y) &&
                        near(witness.local_b[2],gjk_reference.local_b.z) &&
                        near(witness.normal_b[0],gjk_reference.normal_b.x) &&
                        near(witness.normal_b[1],gjk_reference.normal_b.y) &&
                        near(witness.normal_b[2],gjk_reference.normal_b.z) &&
                        near(witness.separation,gjk_reference.separation),
                        "GPU GJK witness differs from source");
            }
        }
        require(edge_caches[pairs[i].edge_handle].initialized==1u &&
                edge_caches[pairs[i].edge_handle].count==
                    std::min<std::uint32_t>(results[i].candidate_count,4u),
                "Source PCM GPU did not retain Sc edge-owned contacts");
        require(results[i].selected_count==
                    std::min<std::uint32_t>(results[i].candidate_count,4u),
                "Source PCM GPU reduced witness count differs from source");
        std::array<std::uint8_t,4> chosen{};
        if(count>4u)
            chosen=fyzz::native::source_pcm_box_batch_selection(
                std::span<const fyzz::native::PcmContactCandidate>{
                    expected.data(),count},1.0f);
        else
            for(std::size_t k=0;k<count;++k)
                chosen[k]=static_cast<std::uint8_t>(k);
        for(std::size_t k=0;k<results[i].selected_count;++k) {
            const auto gpu=(results[i].selected_indices>>(8u*k))&255u;
            require(gpu==chosen[k],
                    "Source PCM GPU reduced witness ordering differs from source");
        }
        for(std::size_t k=0u;!needs_gjk && k<results[i].selected_count;++k) {
            const auto& gpu=edge_caches[pairs[i].edge_handle].contacts[k];
            const auto& cpu=expected[chosen[k]];
            require(near(gpu.local_a[0],cpu.local_a.x) &&
                    near(gpu.local_a[1],cpu.local_a.y) &&
                    near(gpu.local_a[2],cpu.local_a.z) &&
                    near(gpu.local_b[0],cpu.local_b.x) &&
                    near(gpu.local_b[1],cpu.local_b.y) &&
                    near(gpu.local_b[2],cpu.local_b.z) &&
                    near(gpu.normal_b[0],cpu.normal_b.x) &&
                    near(gpu.normal_b[1],cpu.normal_b.y) &&
                    near(gpu.normal_b[2],cpu.normal_b.z) &&
                    near(gpu.separation,cpu.separation),
                    "Source PCM GPU selected witness geometry differs from source");
        }
        generated+=static_cast<std::uint32_t>(count);
        if(count>4u)++reduced_batches;
    }
    require(generated>=4u && reduced_batches>0u,
            "Source PCM GPU fixture did not execute batch reduction");
    {
        const auto& near_cache=edge_caches[507u];
        const auto& far_cache=edge_caches[508u];
        require(near_cache.count==4u && far_cache.count==4u,
                "Translated support contact lost its four witnesses");
        std::array<fyzz::native::PcmContactCandidate,64> origin{},translated{};
        std::size_t origin_count=0u,translated_count=0u;
        const auto generate=[&](std::size_t i,auto& points,std::size_t& n) {
            const auto& a=boxes[i];
            const auto& b=boxes[i+1u];
            return fyzz::native::source_pcm_box_box_candidates(
                vec(a.half_extents),vec(a.position),quat(a.orientation),
                vec(b.half_extents),vec(b.position),quat(b.orientation),
                a.contact_distance+b.contact_distance,points,n);
        };
        require(generate(8u,origin,origin_count) &&
                generate(10u,translated,translated_count) &&
                origin_count==4u && translated_count==4u,
                "Translated CPU support contact lost its four witnesses");
        const auto equal=[](float a,float b) {return std::abs(a-b)<1e-6f;};
        for(std::size_t i=0u;i<4u;++i) {
            const auto& a=near_cache.contacts[i];
            const auto& b=far_cache.contacts[i];
            const auto& x=origin[i];
            const auto& y=translated[i];
            require(equal(x.local_a.x,y.local_a.x) &&
                    equal(x.local_a.y,y.local_a.y) &&
                    equal(x.local_a.z,y.local_a.z) &&
                    equal(x.local_b.x,y.local_b.x) &&
                    equal(x.local_b.y,y.local_b.y) &&
                    equal(x.local_b.z,y.local_b.z) &&
                    equal(x.separation,y.separation),
                    "CPU box clipping depends on absolute position");
            require(equal(b.local_b[0],y.local_b.x) &&
                    equal(b.local_b[1],y.local_b.y) &&
                    equal(b.local_b[2],y.local_b.z),
                    "Translated GPU support witness differs from CPU");
            for(std::size_t axis=0u;axis<3u;++axis)
                require(equal(a.local_a[axis],b.local_a[axis]) &&
                        equal(a.local_b[axis],b.local_b[axis]) &&
                        equal(a.normal_b[axis],b.normal_b[axis]),
                        "GPU box clipping depends on absolute position");
            require(equal(a.separation,b.separation),
                    "GPU translated contact separation changed");
        }
    }
    // An overflowing regeneration must not turn into a cached quiet
    // frame. Retry the same pose, then enlarge only the candidate window.
    const auto overflow_edge=pairs.back().edge_handle;
    require(edge_caches[overflow_edge].initialized==0u &&
            edge_caches[overflow_edge].count==0u,
            "Overflow committed an incomplete Sc PCM edge cache");
    {
        SourceSapDmaNative stream(context,addresses);
        pcm.append(stream,addresses,transforms,geometry,pair_data,schedule_data,
                   result_data,edge_data,args_data,output_data,
                   transforms,0u,
                   static_cast<std::uint32_t>(pairs.size()),capacity,
                   edge_capacity,true);
        stream.wait_at_fetch();
    }
    context.download(root,result_offset,results.data(),sizeof(results));
    require(results.back().status==2u && results.back().regenerated==1u,
            "Same-pose overflow incorrectly used the empty Sc PCM cache");
    pairs.back().candidate_capacity=per_pair;
    upload_routes(pairs);
    {
        SourceSapDmaNative stream(context,addresses);
        pcm.append(stream,addresses,transforms,geometry,pair_data,schedule_data,
                   result_data,edge_data,args_data,output_data,
                   transforms,0u,
                   static_cast<std::uint32_t>(pairs.size()),capacity,
                   edge_capacity,true);
        stream.wait_at_fetch();
    }
    context.download(root,result_offset,results.data(),sizeof(results));
    context.download(root,edge_offset,edge_caches.data(),
                     edge_caches.size()*sizeof(edge_caches[0]));
    require(results.back().status==0u && results.back().regenerated==1u &&
            results.back().candidate_count>1u &&
            edge_caches[overflow_edge].initialized==1u &&
            edge_caches[overflow_edge].count==results.back().selected_count,
            "Sc PCM retry did not regenerate complete witnesses after overflow");
    // A second GPU frame reuses the same Sc edge records without a host
    // candidate upload, second pipeline, or per-pair CPU collision call.
    {
        SourceSapDmaNative stream(context,addresses);
        pcm.append(stream,addresses,transforms,geometry,pair_data,schedule_data,
                   result_data,edge_data,args_data,output_data,
                   transforms,0u,
                   static_cast<std::uint32_t>(pairs.size()),capacity,
                   edge_capacity,true);
        stream.wait_at_fetch();
        require(stream.submission_stats().command_batches==1u,
                "Source PCM refresh split the native device stream");
    }
    context.download(root,result_offset,results.data(),sizeof(results));
    for(std::size_t i=0;i<pairs.size();++i) {
        if(pairs[i].first_element==pairs[i].second_element ||
           pairs[i].edge_handle==source_pcm_refresh_edge_mask)continue;
        require(results[i].regenerated==0u && results[i].status!=2u,
                "Unchanged Sc PCM edge unnecessarily regenerated");
        require(results[i].candidate_count<=4u,
                "Quiet Sc PCM frame did not reuse reduced manifold");
    }
    // A quiet edge may retain four witnesses while only three are
    // inside the contact distance. A three-slot output must succeed,
    // and a two-slot output must report overflow without invalidation.
    constexpr std::size_t filtered_index=base_pairs;
    const auto filtered_edge=pairs[filtered_index].edge_handle;
    auto filtered=edge_caches[filtered_edge];
    require(filtered.initialized==1u && filtered.count==4u,
            "Quiet PCM filtering requires a complete reduced manifold");
    for(std::size_t axis=0;axis<3u;++axis)
        filtered.contacts[3].local_b[axis]-=
            4.0f*filtered.contacts[3].normal_b[axis];
    context.upload(root,edge_offset+
        static_cast<std::size_t>(filtered_edge)*sizeof(filtered),
        &filtered,sizeof(filtered));
    const auto submit_filtered=[&] {
        upload_routes(pairs);
        SourceSapDmaNative stream(context,addresses);
        pcm.append(stream,addresses,transforms,geometry,pair_data,schedule_data,
                   result_data,edge_data,args_data,output_data,
                   transforms,0u,
                   static_cast<std::uint32_t>(pairs.size()),capacity,
                   edge_capacity,true);
        stream.wait_at_fetch();
        context.download(root,result_offset,results.data(),sizeof(results));
    };
    pairs[filtered_index].candidate_capacity=3u;
    submit_filtered();
    require(results[filtered_index].status==0u &&
            results[filtered_index].regenerated==0u &&
            results[filtered_index].candidate_count==3u &&
            results[filtered_index].selected_count==3u,
            "Quiet PCM incorrectly overflowed after witness filtering");
    pairs[filtered_index].candidate_capacity=2u;
    submit_filtered();
    require(results[filtered_index].status==2u &&
            results[filtered_index].regenerated==0u &&
            results[filtered_index].overlapping==1u &&
            results[filtered_index].candidate_count==2u,
            "Quiet PCM failed to report an actual filtered-window overflow");
    pairs[filtered_index].candidate_capacity=3u;
    submit_filtered();
    require(results[filtered_index].status==0u &&
            results[filtered_index].regenerated==0u &&
            results[filtered_index].candidate_count==3u,
            "Quiet PCM failed to recover after enlarging its output window");
    pairs[filtered_index].candidate_capacity=per_pair;
    upload_routes(pairs);
    // Refresh moves the cached witness in the second box's local frame.
    // A small pose change must update separation without invoking SAT.
    const auto prior=edge_caches[pairs[0].edge_handle];
    require(prior.count>0u,"PCM refresh fixture requires retained witnesses");
    const auto bQuat=boxes[1].orientation;
    const float deltaX=0.002f;
    boxes[0].position[0]+=deltaX;
    context.upload(root,input_offset,boxes.data(),sizeof(boxes));
    {
        SourceSapDmaNative stream(context,addresses);
        producer.append(stream,addresses,inputs,bounds,transforms,geometry,
                        inputs,0u,
                        static_cast<std::uint32_t>(boxes.size()),capacity);
        pcm.append(stream,addresses,transforms,geometry,pair_data,schedule_data,
                   result_data,edge_data,args_data,output_data,
                   transforms,0u,
                   static_cast<std::uint32_t>(pairs.size()),capacity,
                   edge_capacity,true);
        stream.wait_at_fetch();
        require(stream.submission_stats().command_batches==1u,
                "Sc PCM pose refresh split the native device stream");
    }
    context.download(root,result_offset,results.data(),sizeof(results));
    context.download(root,edge_offset,edge_caches.data(),
                     edge_caches.size()*sizeof(edge_caches[0]));
    require(results[0].regenerated==0u,
            "Small Sc box motion needlessly regenerated the PCM manifold");
    const auto& old=prior.contacts[0];
    const auto& now=edge_caches[pairs[0].edge_handle].contacts[0];
    const float rz=1.0f-2.0f*bQuat[2]*bQuat[2];
    const float ry=-2.0f*bQuat[2]*bQuat[3];
    const float expectedDepth=old.separation+
        deltaX*(rz*old.normal_b[0]+ry*old.normal_b[1]);
    require(std::abs(now.separation-expectedDepth)<0.001f,
            "Sc PCM GPU refresh did not update B-local witness depth");
    // A larger motion must invalidate this edge and regenerate from the
    // device-owned shape cache; the old manifold cannot be republished.
    boxes[0].position[0]+=0.25f;
    context.upload(root,input_offset,boxes.data(),sizeof(boxes));
    {
        SourceSapDmaNative stream(context,addresses);
        producer.append(stream,addresses,inputs,bounds,transforms,geometry,
                        inputs,0u,
                        static_cast<std::uint32_t>(boxes.size()),capacity);
        pcm.append(stream,addresses,transforms,geometry,pair_data,schedule_data,
                   result_data,edge_data,args_data,output_data,
                   transforms,0u,
                   static_cast<std::uint32_t>(pairs.size()),capacity,
                   edge_capacity,true);
        stream.wait_at_fetch();
    }
    context.download(root,result_offset,results.data(),sizeof(results));
    require(results[0].regenerated==1u,
            "Sc PCM GPU failed to invalidate and regenerate after large motion");
    std::clog<<"PCM fixture: entering sparse EPA verification\n"<<std::flush;
    // Directly exercise source EPA's penetration branch on the sparse
    // device continuation. The ordinary SAT cases above remain unchanged.
    by_id[boxes[0].element_index]=boxes[0];
    std::size_t penetration_pair=pairs.size();
    fyzz::native::PcmContactCandidate expected_epa{};
    for(std::size_t i=0;i<base_pairs && penetration_pair==pairs.size();++i) {
        const auto& a=by_id[pairs[i].first_element];
        const auto& b=by_id[pairs[i].second_element];
        fyzz::native::PcmContactCandidate reference{};
        if(fyzz::native::source_pcm_box_box_gjk_epa(
            vec(a.half_extents),vec(a.position),quat(a.orientation),
            vec(b.half_extents),vec(b.position),quat(b.orientation),
            a.contact_distance+b.contact_distance,reference,nullptr) &&
            reference.separation< -0.0001f) {
            penetration_pair=i;
            expected_epa=reference;
        }
    }
    require(penetration_pair<pairs.size(),
            "Source GPU EPA fixture requires a penetrating GJK/EPA pair");
    // Force exactly this source-verified EPA admission, independent of
    // whether ordinary face clipping would have supplied a witness.
    auto epa_results=results;
    for(auto& result:epa_results)
        if(result.status==3u)result.status=0u;
    auto& admitted=epa_results[penetration_pair];
    admitted.status=3u;
    admitted.overlapping=1u;
    admitted.candidate_count=0u;
    admitted.selected_count=0u;
    admitted.selected_indices=0u;
    const auto extent=static_cast<std::uint32_t>(penetration_pair+1u);
    // An unselected status-3 tail must not enter continuation even when
    // it falls in the final partially populated workgroup.
    require(extent<epa_results.size(),"Counted EPA fixture needs a stale tail");
    for(std::size_t i=extent;i<epa_results.size();++i)epa_results[i].status=3u;
    context.upload(root,result_offset,epa_results.data(),sizeof(epa_results));
    context.upload(selected_buffer,0u,&extent,4u);
    const std::array<std::uint32_t,6> selected_dimensions{
        (extent+31u)/32u,1u,1u,(extent+127u)/128u,1u,1u};
    context.upload(selected_args_buffer,0u,selected_dimensions.data(),24u);
    const auto edge=pairs[penetration_pair].edge_handle;
    SourcePcmScEdgeCacheNative pending_cache{};
    context.download(root,edge_offset+edge*sizeof(pending_cache),
                     &pending_cache,sizeof(pending_cache));
    pending_cache.count=0u;
    pending_cache.initialized=1u;
    pending_cache.needs_gjk=1u;
    context.upload(root,edge_offset+edge*sizeof(pending_cache),
                   &pending_cache,sizeof(pending_cache));
    const auto append_selected_continuation=[&](SourceSapDmaNative& stream) {
        if(staged_gjk)
            sparse.append(stream,addresses,result_data,work_data,args_data,
                          static_cast<std::uint32_t>(pairs.size()),selected_count,selected_args+12u);
        else
            epa_pending.append(stream,addresses,result_data,work_data,args_data,
                static_cast<std::uint32_t>(pairs.size()),0u,0u,
                SourcePcmSparseEpaNativeStage::Operation::Reset);
        append_gjk(stream,true);
        if(staged_gjk)
            epa_pending.append(stream,addresses,result_data,work_data,
                               args_data,static_cast<std::uint32_t>(pairs.size()),
                               selected_count,selected_args+12u);
        epa.append(stream,addresses,transforms,geometry,pair_data,result_data,
                   edge_data,work_data,args_data,output_data,
                   transforms,0u,
                   static_cast<std::uint32_t>(pairs.size()),capacity,
                   edge_capacity,0u,0u,0u,0u,0u,
                   static_cast<std::uint32_t>(pairs.size()));
    };
    {
        SourceSapDmaNative stream(context,addresses);
        append_selected_continuation(stream);
        stream.wait_at_fetch();
        require(stream.submission_stats().command_batches==1u,
                "Source EPA continuation split the native GPU command batch");
    }
    context.download(root,result_offset,results.data(),sizeof(results));
    context.download(root,edge_offset+edge*sizeof(pending_cache),
                     &pending_cache,sizeof(pending_cache));
    context.download(args_buffer,0u,indirect.data(),sizeof(indirect));
    require(indirect==std::array<std::uint32_t,3>{1u,1u,1u},
            "GPU EPA continuation did not consume one sparse work item");
    require(std::memcmp(results.data()+extent,epa_results.data()+extent,
                        (results.size()-extent)*sizeof(results[0]))==0,
            "Counted continuation modified unselected result slots");
    download_publication(pairs.size());
    const auto& epa_published=published[penetration_pair];
    if(!(epa_published.edge==edge && epa_published.status()==0u &&
         epa_published.cached_count()==1u && epa_published.count()==1u &&
         epa_published.selected_and_regenerated()==0x80000001u &&
         near(epa_published.points[0].separation,expected_epa.separation)))
        throw std::runtime_error(
            "Sparse EPA publication mismatch pair="+
            std::to_string(penetration_pair)+
            " edge="+std::to_string(edge)+"/"+
            std::to_string(epa_published.edge)+
            " status="+std::to_string(epa_published.status())+
            " cache="+std::to_string(epa_published.cached_count())+
            " emit="+std::to_string(epa_published.count())+
            " selected="+std::to_string(epa_published.selected_and_regenerated())+
            " depth="+std::to_string(epa_published.points[0].separation)+
            "/"+std::to_string(expected_epa.separation)+
            " candidate="+std::to_string(results[penetration_pair].candidate_count)+
            " result_status="+std::to_string(results[penetration_pair].status));
    const auto& finished=results[penetration_pair];
    const auto& witness=pending_cache.contacts[0];
    require(finished.status==0u && finished.candidate_count==1u &&
            finished.selected_count==1u &&
            pending_cache.count==1u && pending_cache.needs_gjk==0u &&
            near(witness.separation,expected_epa.separation) &&
            near(witness.local_a[0],expected_epa.local_a.x) &&
            near(witness.local_a[1],expected_epa.local_a.y) &&
            near(witness.local_a[2],expected_epa.local_a.z) &&
            near(witness.local_b[0],expected_epa.local_b.x) &&
            near(witness.local_b[1],expected_epa.local_b.y) &&
            near(witness.local_b[2],expected_epa.local_b.z) &&
            near(witness.normal_b[0],expected_epa.normal_b.x) &&
            near(witness.normal_b[1],expected_epa.normal_b.y) &&
            near(witness.normal_b[2],expected_epa.normal_b.z),
            "GPU EPA contact differs from native source penetration witness");
    std::clog<<"PCM fixture: sparse EPA published\n"<<std::flush;
    // Retain the previous nonzero EPA dimensions and stale status-3 tail.
    // The next counted empty epoch must reset the queue without executing
    // any numerical lane, even though no candidate group initialized it.
    {
        const std::uint32_t zero=0u;
        const std::array<std::uint32_t,6> empty_dimensions{0u,1u,1u,0u,1u,1u};
        context.upload(selected_buffer,0u,&zero,4u);
        context.upload(selected_args_buffer,0u,empty_dimensions.data(),24u);
        SourceSapDmaNative stream(context,addresses);
        append_selected_continuation(stream);
        stream.wait_at_fetch();
        context.download(args_buffer,0u,indirect.data(),sizeof(indirect));
        auto untouched=results;
        context.download(root,result_offset,untouched.data(),sizeof(untouched));
        require(indirect==empty_indirect &&
                std::memcmp(untouched.data(),results.data(),sizeof(results))==0,
            "Empty selected continuation reused stale numerical work");
    }
    // A quiet refresh publishes the retained EPA witness directly.
    {
        SourceSapDmaNative stream(context,addresses);
        pcm.append(stream,addresses,transforms,geometry,pair_data,schedule_data,
                   result_data,edge_data,args_data,output_data,
                   transforms,0u,
                   static_cast<std::uint32_t>(pairs.size()),capacity,
                   edge_capacity,true);
        stream.wait_at_fetch();
    }
    context.download(root,result_offset,results.data(),sizeof(results));
    download_publication(pairs.size());
    const auto& quiet_published=published[penetration_pair];
    require(quiet_published.edge==edge && quiet_published.status()==0u &&
            quiet_published.cached_count()==1u &&
            quiet_published.count()==1u &&
            quiet_published.selected_and_regenerated()==1u &&
            near(quiet_published.points[0].separation,expected_epa.separation),
            "Quiet Sc refresh did not preserve its Gu world contact");
    const auto& quiet=results[penetration_pair];
    context.download(root,edge_offset+edge*sizeof(pending_cache),
                     &pending_cache,sizeof(pending_cache));
    require(quiet.status==0u && quiet.regenerated==0u &&
            quiet.candidate_count==1u && quiet.selected_count==1u &&
            pending_cache.count==1u &&
            near(pending_cache.contacts[0].separation,expected_epa.separation),
            "Quiet Sc PCM failed to publish directly from retained EPA history");
    // An explicitly admitted, source-separated pair must not retain
    // an overlapping result after the GJK/EPA continuation rejects it.
    std::size_t separated_pair=pairs.size();
    for(std::size_t i=0;i<base_pairs;++i)
        if(pairs[i].first_element==1u &&
           pairs[i].second_element==31u) {
            separated_pair=i;
            break;
        }
    require(separated_pair<pairs.size(),
            "Source EPA rejection fixture lacks a separated pair");
    const auto& farA=by_id[pairs[separated_pair].first_element];
    const auto& farB=by_id[pairs[separated_pair].second_element];
    fyzz::native::PcmContactCandidate far_reference{};
    require(!fyzz::native::source_pcm_box_box_gjk_epa(
                vec(farA.half_extents),vec(farA.position),
                quat(farA.orientation),vec(farB.half_extents),
                vec(farB.position),quat(farB.orientation),
                farA.contact_distance+farB.contact_distance,
                far_reference,nullptr),
            "Source separated GJK fixture unexpectedly generated contact");
    auto rejected_results=results;
    for(auto& result:rejected_results)
        if(result.status==3u)result.status=0u;
    auto& rejected=rejected_results[separated_pair];
    rejected.status=3u;
    rejected.overlapping=1u;
    rejected.candidate_count=0u;
    rejected.selected_count=0u;
    rejected.selected_indices=0u;
    context.upload(root,result_offset,rejected_results.data(),
                   sizeof(rejected_results));
    const auto far_edge=pairs[separated_pair].edge_handle;
    SourcePcmScEdgeCacheNative far_cache{};
    far_cache.initialized=1u;
    far_cache.needs_gjk=1u;
    context.upload(root,edge_offset+far_edge*sizeof(far_cache),
                   &far_cache,sizeof(far_cache));
    {
        seed_compaction();
        SourceSapDmaNative stream(context,addresses);
        if(staged_gjk)
            sparse.append(stream,addresses,result_data,work_data,args_data,
                          static_cast<std::uint32_t>(pairs.size()));
        append_gjk(stream);
        if(staged_gjk)
            epa_pending.append(stream,addresses,result_data,work_data,
                               args_data,static_cast<std::uint32_t>(pairs.size()));
        epa.append(stream,addresses,transforms,geometry,pair_data,result_data,
                   edge_data,work_data,args_data,output_data,
                   transforms,0u,
                   static_cast<std::uint32_t>(pairs.size()),capacity,
                   edge_capacity,0u,0u,0u,0u,0u,
                   static_cast<std::uint32_t>(pairs.size()));
        stream.wait_at_fetch();
    }
    context.download(root,result_offset,results.data(),sizeof(results));
    context.download(root,edge_offset+far_edge*sizeof(far_cache),
                     &far_cache,sizeof(far_cache));
    require(results[separated_pair].status==0u &&
            results[separated_pair].overlapping==0u &&
            results[separated_pair].candidate_count==0u &&
            results[separated_pair].selected_count==0u &&
            far_cache.count==0u && far_cache.needs_gjk==0u,
            "Rejected GPU EPA continuation retained a false Sc overlap");

    // Source Sc's resetManagerCachedState retires the live contact count,
    // not the GPU allocation. Poison four old witnesses to verify that
    // a reset ignores stale slots, publishes no false Gu touch, and
    // leaves those unreachable slots untouched rather than zero-filling
    // the entire 240-byte persistent EdgeIndex record.
    SourcePcmScEdgeCacheNative stale{};
    stale.initialized=1u;
    stale.count=4u;
    stale.needs_gjk=1u;
    stale.contacts[0].local_a[0]=11.125f;
    stale.contacts[0].normal_b[1]=-0.75f;
    stale.contacts[3].local_b[2]=-13.5f;
    stale.contacts[3].separation=-6.25f;
    context.upload(root,edge_offset+far_edge*sizeof(stale),
                   &stale,sizeof(stale));
    pairs[separated_pair].candidate_capacity|=source_pcm_reset_cache_bit;
    upload_routes(pairs);
    // Change only execution order after authoring the manager reset.
    const std::size_t moved=separated_pair==0u?1u:0u;
    const auto other_edge=pairs[moved].edge_handle;
    context.upload(root,schedule_offset+moved*4u,&far_edge,sizeof(far_edge));
    context.upload(root,schedule_offset+separated_pair*4u,&other_edge,sizeof(other_edge));
    {
        SourceSapDmaNative stream(context,addresses);
        pcm.append(stream,addresses,transforms,geometry,pair_data,schedule_data,
                   result_data,edge_data,args_data,output_data,
                   transforms,0u,
                   static_cast<std::uint32_t>(pairs.size()),capacity,
                   edge_capacity,true);
        stream.wait_at_fetch();
    }
    context.download(root,result_offset,results.data(),sizeof(results));
    context.download(root,edge_offset+far_edge*sizeof(stale),
                     &far_cache,sizeof(far_cache));
    require(results[moved].edge_handle==far_edge &&
            results[moved].status==0u &&
            results[moved].regenerated==1u &&
            results[moved].candidate_count==0u &&
            far_cache.initialized==1u && far_cache.count==0u &&
            far_cache.needs_gjk==0u &&
            std::memcmp(far_cache.contacts,stale.contacts,
                        sizeof(stale.contacts))==0,
        "Sc GPU PCM reset reused or cleared unreachable Gu witnesses");
    pairs[separated_pair].candidate_capacity&=~source_pcm_reset_cache_bit;

    // One persistent source edge must publish touch, separation, return,
    // and rollback-reset continuity without a second device graph.
    const auto original_x=boxes[0].position[0];
    const auto advance_touch=[&] {
        context.upload(root,input_offset,boxes.data(),sizeof(boxes));
        upload_routes(pairs);
        SourceSapDmaNative stream(context,addresses);
        producer.append(stream,addresses,inputs,bounds,transforms,geometry,
                        inputs,0u,
                        static_cast<std::uint32_t>(boxes.size()),capacity);
        pcm.append(stream,addresses,transforms,geometry,pair_data,schedule_data,
                   result_data,edge_data,args_data,output_data,
                   transforms,0u,
                   static_cast<std::uint32_t>(pairs.size()),capacity,
                   edge_capacity,true);
        stream.wait_at_fetch();
        download_publication(pairs.size());
        require(published[0].status()==0u,
                "Source device Sc touch publication failed");
    };
    boxes[0].position[0]=100.f;
    advance_touch();
    require(published[0].count()==0u &&
            published[0].touch_transition()==
                fyzz::native::GpuPcmTouchTransition::Lost,
            "Separating the same GPU Sc edge did not publish touch loss");
    boxes[0].position[0]=original_x;
    advance_touch();
    require(published[0].count()>0u &&
            published[0].touch_transition()==
                fyzz::native::GpuPcmTouchTransition::Found,
            "Returning GPU Sc contact did not publish a new physical touch");
    pairs[0].candidate_capacity|=
        source_pcm_reset_cache_bit|source_pcm_prior_touch_bit;
    advance_touch();
    require(published[0].count()>0u &&
            published[0].touch_transition()==
                fyzz::native::GpuPcmTouchTransition::Persists,
            "Reset source Sc edge discarded its previously published touch");
    std::uint32_t consumed_refresh=0u;
    context.download(root,schedule_offset,&consumed_refresh,sizeof(consumed_refresh));
    std::uint32_t consumed_route=0u;
    context.download(root,pair_offset+std::size_t(pairs[0].edge_handle)*16u+12u,
                     &consumed_route,sizeof(consumed_route));
    require(consumed_refresh==pairs[0].edge_handle &&
            consumed_route==(pairs[0].candidate_capacity&0x4fffffffu),
        "PCM candidate did not consume its manager-local reset and prior-touch bits");

    // A host-owned lane may reuse a previous device continuation slot.
    // It must retire that admission without touching the resident witness.
    {
        auto host_pair=pairs[0];
        host_pair.candidate_capacity=source_pcm_host_gu_bit|
            source_pcm_reset_cache_bit|source_pcm_prior_touch_bit;
        const std::array<PairCase,1> host_pairs{host_pair};
        upload_routes(host_pairs);
        SourcePcmBoxPairResultNative stale{};
        stale.status=3u;
        stale.edge_handle=0xffffffffu;
        stale.face_publication_pending=1u;
        context.upload(root,result_offset,&stale,sizeof(stale));
        const auto edge=host_pair.edge_handle;
        fyzz::native::GpuPcmBoxResult before{},after{};
        context.download(root,output_offset+edge*84u,&before,sizeof(before));
        SourceSapDmaNative stream(context,addresses);
        pcm.append(stream,addresses,transforms,geometry,pair_data,schedule_data,
                   result_data,edge_data,args_data,output_data,
                   transforms,0u,1u,capacity,edge_capacity,true);
        stream.wait_at_fetch();
        context.download(root,result_offset,&stale,sizeof(stale));
        context.download(root,output_offset+edge*84u,&after,sizeof(after));
        context.download(root,schedule_offset,&consumed_refresh,sizeof(consumed_refresh));
        context.download(root,pair_offset+std::size_t(edge)*16u+12u,
                         &consumed_route,sizeof(consumed_route));
        require(consumed_refresh==(edge|source_pcm_host_gu_bit) &&
                consumed_route==0u && stale.status==0u && stale.edge_handle==edge &&
                stale.face_publication_pending==0u &&
                std::memcmp(&before,&after,sizeof(before))==0,
                "Host Gu lane retained stale device continuation ownership");
    }

    // Host-only and mixed Gu producers publish through one EdgeIndex.
    // Both journal layouts restore every byte of a rejected contact history.
    {
        constexpr std::size_t n=4u;
        constexpr std::array<std::uint32_t,n> touch_edges{
            17u,30u,43u,56u};
        std::array<fyzz::native::GpuPcmBoxResult,n> gu{};
        std::array<std::array<std::uint32_t,60>,n> before{};
        std::array<fyzz::native::GpuPcmBoxResult,n> old_witness{};
        for(std::size_t i=0u;i<n;++i) {
            gu[i].edge=touch_edges[i];
            gu[i].set_primitive(i<2u?1u:0u,i==1u || i==2u);
            before[i][3]=0xabcdef00u+static_cast<std::uint32_t>(i);
            before[i][18]=7u+static_cast<std::uint32_t>(i);
            before[i][19]=11u+static_cast<std::uint32_t>(i);
            context.upload(root,edge_offset+touch_edges[i]*240u,
                           before[i].data(),240u);
            old_witness[i].edge=touch_edges[i];
            old_witness[i].set_primitive(1u,true);
            old_witness[i].normal={0.f,1.f,0.f};
            context.upload(root,output_offset+touch_edges[i]*84u,
                           &old_witness[i],84u);
        }
        context.upload(root,result_offset,gu.data(),sizeof(gu));
        constexpr auto journal_bytes=n*SourceScContactHistoryNativeStage::pcm_record_bytes;
        const auto journal_buffer=context.create_buffer(
            journal_bytes,MemoryPlacement::DeviceLocal);
        const auto journal_data=addresses.register_slice(
            journal_buffer,0u,journal_bytes);
        SourceScContactHistoryNativeStage history(
            context,shader(journal_shader));
        const auto check=[&](bool touched) {
            for(std::size_t i=0u;i<n;++i) {
                std::array<std::uint32_t,60> actual{};
                context.download(root,edge_offset+touch_edges[i]*240u,
                                 actual.data(),240u);
                fyzz::native::GpuPcmBoxResult world{};
                context.download(root,output_offset+touch_edges[i]*84u,&world,84u);
                require(std::memcmp(&world,touched?&gu[i]:&old_witness[i],84u)==0,
                    "Sc transaction lost persistent world witness");
                if(!touched) {
                    require(actual==before[i],
                        "Rejected Sc Gu epoch did not restore EdgeIndex history");
                    continue;
                }
                const bool expected_current=i<2u;
                const bool expected_prior=i==1u || i==2u;
                const auto emitted=expected_current?1u:0u;
                const auto physical_touch=
                    0x10000u|(emitted<<8u)|std::uint32_t(expected_current);
                require(actual[18]==physical_touch &&
                        actual[19]==static_cast<std::uint32_t>(expected_prior) &&
                        actual[3]==before[i][3],
                        "Device Sc touch disagrees with source Gu transition");
            }
        };
        const auto run=[&](bool mixed) {
            if(mixed) {
                std::array<PairCase,n> source{};
                for(std::size_t i=0u;i<n;++i)
                    source[i]={1u,6u,touch_edges[i],0u,
                        (i&1u)?source_pcm_host_gu_bit:1u};
                upload_routes(source);
            }
            SourceSapDmaNative stream(context,addresses);
            if(mixed) {
                history.append(stream,addresses,
                    SourceScContactHistoryNativeStage::Phase::Snapshot,
                    schedule_data,edge_data,journal_data,output_data,
                    static_cast<std::uint32_t>(n),edge_capacity);
                // Model the distinct GPU and host witness writes after the snapshot.
                auto& uploads=stream.upload_scratch();
                std::array<std::array<std::uint32_t,2>,n> physical{};
                for(std::size_t i=0u;i<n;++i) {
                    uploads.push_back({output_data+touch_edges[i]*84u,&gu[i],84u});
                    if((i&1u)==0u) {
                        physical[i]={0x10000u|(i<2u?0x101u:0u),std::uint32_t(i==2u)};
                        uploads.push_back({edge_data+touch_edges[i]*240u+72u,
                                           physical[i].data(),8u});
                    }
                }
                stream.queue_uploads(uploads);
            }
            history.append(stream,addresses,
                mixed?SourceScContactHistoryNativeStage::Phase::PublishHostTouch:
                      SourceScContactHistoryNativeStage::Phase::PublishHostWithSnapshot,
                mixed?schedule_data:result_data,edge_data,journal_data,output_data,
                static_cast<std::uint32_t>(n),edge_capacity);
            stream.wait_at_fetch();
            check(true);
            // Reuse the execution inputs before restoring the rejected epoch.
            if(mixed)upload_routes(std::span<const PairCase>{});
            else {
                std::array<fyzz::native::GpuPcmBoxResult,n> discarded{};
                context.upload(root,result_offset,discarded.data(),sizeof(discarded));
            }
            history.append(stream,addresses,
                mixed?SourceScContactHistoryNativeStage::Phase::Restore:
                      SourceScContactHistoryNativeStage::Phase::RestoreHost,
                0u,edge_data,journal_data,output_data,
                static_cast<std::uint32_t>(n),edge_capacity);
            stream.wait_at_fetch();
            check(false);
        };
        run(false);
        run(true);
        addresses.unregister_slice(journal_data);
        context.destroy_buffer(journal_buffer);
    }

    {
        constexpr float c=0.7071067811865476f;
        constexpr std::uint32_t plane_edges[2]={750u,751u};
        constexpr auto reset=source_pcm_plane_bit|source_pcm_reset_cache_bit|16u;
        std::array<SourceScBoxTransformInputNative,2> capsules{{
            {1u,{0.f,0.49f,0.f},{0.f,0.f,0.f,1.f},{1.5f,0.5f,0.5f},0.02f},
            {6u,{4.f,1.4f,0.f},{0.f,0.f,c,c},{1.5f,0.5f,0.5f},0.02f}
        }};
        for(auto& capsule:capsules) {
            capsule.geometry_kind=3u;
            capsule.reserved[2]=std::bit_cast<std::uint32_t>(1.f);
        }
        std::array<PairCase,2> plane_pairs{{
            {std::bit_cast<std::uint32_t>(0.f),1u,plane_edges[0],
                std::bit_cast<std::uint32_t>(0.04f),reset},
            {std::bit_cast<std::uint32_t>(0.f),6u,plane_edges[1],
                std::bit_cast<std::uint32_t>(0.04f),reset}
        }};
        const auto execute=[&] {
            context.upload(root,input_offset,capsules.data(),sizeof(capsules));
            upload_routes(plane_pairs);
            SourceSapDmaNative stream(context,addresses);
            producer.append(stream,addresses,inputs,bounds,transforms,geometry,
                            inputs,0u,2u,capacity);
            pcm.append(stream,addresses,transforms,geometry,pair_data,schedule_data,
                       result_data,edge_data,args_data,output_data,
                       transforms,0u,2u,capacity,edge_capacity,true);
            stream.wait_at_fetch();
            require(stream.submission_stats().command_batches==1u,
                    "Capsule plane introduced an extra GPU submission");
            download_publication(2u);
            for(unsigned i=0u;i<2u;++i)
                require(published[i].status()==0u &&
                        published[i].edge==plane_edges[i],
                        "Capsule plane lost Sc manager identity");
        };
        execute();
        require(published[0].count()==2u && published[1].count()==1u &&
                published[0].touch_transition()==fyzz::native::GpuPcmTouchTransition::Found &&
                published[1].touch_transition()==fyzz::native::GpuPcmTouchTransition::Found,
                "Capsule plane witness count or touch admission");
        require(near(published[0].points[0].separation,-0.01f) &&
                near(published[0].points[1].separation,-0.01f) &&
                near(published[0].points[0].position.x,-1.f) &&
                near(published[0].points[1].position.x,1.f) &&
                near(published[1].points[0].separation,-0.1f) &&
                near(published[1].points[0].position.x,4.f) &&
                near(published[0].normal.y,1.f) && near(published[1].normal.y,1.f),
                "Capsule plane surface witnesses differ from analytic geometry");
        for(auto& pair:plane_pairs)pair.candidate_capacity&=~source_pcm_reset_cache_bit;
        capsules[0].position[1]=2.f;
        capsules[1].position[1]=3.f;
        execute();
        require(published[0].count()==0u && published[1].count()==0u &&
                published[0].touch_transition()==fyzz::native::GpuPcmTouchTransition::Lost &&
                published[1].touch_transition()==fyzz::native::GpuPcmTouchTransition::Lost,
                "Capsule plane retained a separated contact");
        capsules[0].position[1]=0.49f;
        capsules[1].position[1]=1.4f;
        execute();
        require(published[0].count()==2u && published[1].count()==1u &&
                published[0].touch_transition()==fyzz::native::GpuPcmTouchTransition::Found &&
                published[1].touch_transition()==fyzz::native::GpuPcmTouchTransition::Found,
                "Capsule plane lost returning contacts");
    }
    release_allocations();
}
}
int main(int argc,char** argv) {
    try {
        require(argc==10,
                "Expected transforms, PCM, compact, GJK, EPA, reducer, publisher, reset and contact-history shaders");
#ifdef FYZZXYZZY_TEST_D3D12
        Context context(Backend::D3D12);
#else
        Context context(Backend::Vulkan);
#endif
        verify(context,argv[1],argv[2],argv[3],argv[4],argv[5],argv[6],argv[7],argv[8],argv[9]);
        std::cout<<"Source PCM GPU box candidate parity PASS\n";
        return 0;
    }catch(const std::exception& error) {
        std::cerr<<"Source PCM GPU box candidate parity FAILED: "
                 <<error.what()<<'\n';
        return 1;
    }
}
