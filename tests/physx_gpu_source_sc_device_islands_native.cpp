// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

#include "fyzzxyzzy/compute.h"
#include "physx_gpu/source_sc_device_islands_native.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <span>
#include <utility>
#include <variant>
#include <vector>

namespace {
using namespace fyzz::compute;
using namespace fyzz::physx_gpu;
constexpr std::uint32_t invalid=0xffffffffu;

void require(bool condition,const char* message) {
    if(!condition)throw std::runtime_error(message);
}
ShaderBinary load_shader(const char* filename) {
    std::ifstream file(filename,std::ios::binary);
    require(bool(file),"Missing device Sc island shader");
    ShaderBinary shader{};
#ifdef FYZZXYZZY_TEST_D3D12
    shader.format=ShaderFormat::Dxil;
#else
    shader.format=ShaderFormat::Spirv;
#endif
    shader.bytes.assign(std::istreambuf_iterator<char>{file},
                        std::istreambuf_iterator<char>{});
    require(!shader.bytes.empty(),"Empty device Sc island shader");
    return shader;
}

template<class T>
T load(std::span<const std::byte> bytes,std::size_t offset) {
    require(offset<=bytes.size() && sizeof(T)<=bytes.size()-offset,
            "Device Sc island result span truncated");
    T result{};
    std::memcpy(&result,bytes.data()+offset,sizeof(result));
    return result;
}

void verify(Context& context,const char* filename,const char* compact_filename,
            const char* topology_filename,const char* radix_filename) {
    struct DeviceResult {
        SourceScDeviceIslandLayout first{};
        std::vector<std::byte> second{};
        std::uint32_t node_count=0u,edge_count=0u,contact_count=0u;
        bool stable_contact_tokens=false;
    };
    using Clock=std::chrono::steady_clock;
    const auto pipeline_start=Clock::now();
    std::cerr<<"Creating Sc admission pipeline\n";
    SourceScDeviceIslandsNativeStage stage(
        context,load_shader(filename),load_shader(compact_filename),
        load_shader(topology_filename),load_shader(radix_filename));
    std::cerr<<"Sc admission pipeline ready in "
             <<std::chrono::duration<double>(Clock::now()-pipeline_start).count()
             <<" s\n";
    std::size_t case_number=0u;
    const auto evaluate=[&](std::uint32_t node_count,
                            const std::vector<SourceScDeviceIslandEdge>& edges,
                            std::vector<std::uint32_t> touches,
                            std::vector<std::uint32_t> node_flags={},
                            std::vector<std::uint32_t> prior_touches={},
                            std::optional<SourceScDeviceIslandSources> limits=std::nullopt,
                            std::vector<std::uint32_t> remap={},
                            std::optional<std::uint32_t> remap_capacity=std::nullopt,
                            std::vector<std::uint32_t> joint_remap={},
                            std::uint32_t joint_row_capacity=0u,
                            const DeviceResult* previous=nullptr,
                            bool retain_projection=false,
                            std::vector<std::uint32_t> actor_words={},
                            std::uint32_t contact_epoch=0u) {
        const auto start=Clock::now();
        std::cerr<<"Sc admission case "<<++case_number<<": "<<node_count
                 <<" nodes, "<<edges.size()<<" edges, "
                 <<(previous?"retained":"new")<<" roots\n";
        constexpr std::size_t record_bytes=240u;
        // Joint-only scenes have no physical-touch arena. Active seeds
        // and authored iteration limits remain separate from connectivity.
        if(node_flags.empty() && !(limits && limits->edge_revision)) {
            node_flags.resize(node_count);
            for(std::uint32_t node=0u;node<node_count;++node)
                node_flags[node]=(4u+node%3u)|
                    ((1u+node%2u)<<8u)|
                    (node%4u==0u?source_sc_device_island_active_bit:0u);
        }
        // Default fixture limits represent actual typed Dy source
        // tables; targeted tests can narrow one independently.
        SourceScDeviceIslandSources sources{};
        for(const auto& edge:edges) {
            if((edge.kind&source_sc_device_island_no_response_bit)!=0u ||
               edge.source_index>=0x40000000u)continue;
            auto& count=(edge.kind&source_sc_device_island_joint_bit)==0u
                ?sources.contact_managers:
                (edge.kind&source_sc_device_island_device_joint_bit)!=0u
                    ?sources.joint_sources:sources.full_descriptors;
            count=std::max(count,edge.source_index+1u);
        }
        if(limits)sources=*limits;
        require(node_flags.size()==(sources.edge_revision?0u:std::size_t(node_count))+
                    std::size_t(sources.speculative_bridge_count)*2u+
                    sources.speculative_seed_count,
                "Device Sc test node metadata does not cover its graph");
        const auto responses=static_cast<std::uint32_t>(std::count_if(
            edges.begin(),edges.end(),[](const auto& edge) {
                return (edge.kind&source_sc_device_island_no_response_bit)==0u;
            }));
        const auto layout=SourceScDeviceIslandLayout::for_counts(
            node_count,static_cast<std::uint32_t>(edges.size()),
            sources.contact_managers,responses,
            sources.actor_slot_end,sources.edge_revision && sources.pcm_capacity.sources?
                static_cast<std::uint32_t>(touches.size()):0u);
        std::vector<fyzz::native::GpuDyCandidateEdge> joints;
        std::vector<fyzz::native::GpuDyCandidateContact> records;
        std::vector<std::uint32_t> order;
        if(sources.edge_revision) {
            records.resize(touches.size());
            for(std::size_t i=0u;i<edges.size();++i) {
                const auto& edge=edges[i];
                if(i<sources.joint_sources)
                    joints.push_back({edge.edge_index,edge.node_a,edge.node_b,edge.kind});
                else {
                    records.at(edge.edge_index)={edge.node_a,edge.node_b,
                        edge.kind&~source_sc_device_island_no_response_bit};
                    order.push_back(edge.edge_index);
                }
            }
            sources.contact_records=records;
            sources.contact_order=order;
        }
        const auto edge_bytes=sources.edge_revision
            ?joints.size()*sizeof(joints[0]):edges.size()*sizeof(edges[0]);
        const void* edge_data=sources.edge_revision
            ?static_cast<const void*>(joints.data()):edges.data();
        const auto input_bytes=std::max<std::size_t>(
            sizeof(SourceScDeviceIslandEdge),edge_bytes+sources.actor_ids.size_bytes());
        const auto edge_buffer=context.create_buffer(
            input_bytes,MemoryPlacement::DeviceLocal);
        const auto touch_bytes=std::max<std::size_t>(
            record_bytes,touches.size()*record_bytes);
        const auto touch_buffer=context.create_buffer(
            touch_bytes,MemoryPlacement::DeviceLocal);
        const auto node_bytes=std::max<std::size_t>(
            sizeof(std::uint32_t),
            (node_flags.size()+joint_remap.size())*sizeof(node_flags[0]));
        const auto node_buffer=context.create_buffer(
            node_bytes,MemoryPlacement::DeviceLocal);
        const auto output_buffer=context.create_buffer(
            layout.bytes,MemoryPlacement::DeviceLocal);
        const auto dispatch_buffer=context.create_buffer(
            sizeof(SourceScDeviceIslandDispatch),MemoryPlacement::DeviceLocal);
        const auto actor_buffer=actor_words.empty()?BufferId{}:context.create_buffer(
            actor_words.size()*sizeof(std::uint32_t),MemoryPlacement::DeviceLocal);
        const auto contact_record_bytes=records.size()*sizeof(records[0]);
        const auto order_bytes=order.size()*sizeof(order[0]);
        const auto contact_bytes=order.empty()?0u:contact_record_bytes;
        const auto contact_buffer=contact_bytes?context.create_buffer(
            contact_bytes,MemoryPlacement::DeviceLocal):BufferId{};
        const auto order_buffer=order_bytes?context.create_buffer(
            order_bytes,MemoryPlacement::DeviceLocal):BufferId{};
        CudaDeviceAddressMap addresses{};
        const auto contact_addr=contact_buffer?addresses.register_slice(
            contact_buffer,0u,contact_bytes):0u;
        const auto order_addr=order_buffer?addresses.register_slice(
            order_buffer,0u,order_bytes):0u;
        const auto edge_addr=addresses.register_slice(
            edge_buffer,0u,input_bytes);
        const auto touch_addr=addresses.register_slice(
            touch_buffer,0u,touch_bytes);
        const auto node_addr=addresses.register_slice(
            node_buffer,0u,node_bytes);
        const auto output_addr=addresses.register_slice(
            output_buffer,0u,layout.bytes);
        const auto dispatch_addr=addresses.register_slice(
            dispatch_buffer,0u,sizeof(SourceScDeviceIslandDispatch));
        const auto actor_bytes=actor_words.size()*sizeof(std::uint32_t);
        const auto actor_addr=actor_buffer?addresses.register_slice(actor_buffer,0u,actor_bytes):0u;
        std::vector<SourceSapUpload> uploads{
            {edge_addr,edge_data,edge_bytes},
            {edge_addr+edge_bytes,
                sources.actor_ids.data(),sources.actor_ids.size_bytes()},
            {node_addr,node_flags.data(),node_flags.size()*sizeof(node_flags[0])}};
        if(actor_addr)uploads.push_back({actor_addr,actor_words.data(),actor_bytes});
        if(contact_addr) {
            uploads.push_back({contact_addr,records.data(),contact_record_bytes});
            uploads.push_back({order_addr,order.data(),order_bytes});
        }
        constexpr std::array<std::uint32_t,4> prior{
            0xffffffffu,0xffffffffu,0xffffffffu,0xffffffffu};
        if(!node_count)
            uploads.push_back({output_addr,prior.data(),sizeof(prior)});
        if(prior_touches.empty())prior_touches=touches;
        require(prior_touches.size()==touches.size(),
                "Device Sc test touch snapshots have different capacities");
        std::vector<std::uint32_t> history(touches.size()*60u,0u);
        for(std::size_t i=0u;i<touches.size();++i) {
            history[i*60u+18u]=touches[i];
            history[i*60u+19u]=prior_touches[i];
        }
        uploads.push_back({touch_addr,history.data(),
                           history.size()*sizeof(history[0])});
        if(previous) {
            require(previous->node_count==node_count &&
                    previous->edge_count==edges.size() &&
                    previous->contact_count==sources.contact_managers &&
                    previous->first.response_capacity==responses &&
                    previous->second.size()==layout.bytes,
                    "Retained Sc fixture layout changed");
            uploads.push_back({output_addr,previous->second.data(),layout.bytes});
        }
        SourceSapDmaNative stream(context,addresses);
        stream.queue_uploads(uploads);
        const auto upload_commands=stream.commands().size();
        stage.append(stream,addresses,edge_addr,touch_addr,
                     node_flags.empty()?0u:node_addr,output_addr,
                     dispatch_addr,node_count,static_cast<std::uint32_t>(edges.size()),
                     static_cast<std::uint32_t>(touches.size()),sources,layout,
                     previous!=nullptr,retain_projection,{actor_addr,actor_bytes},
                     {contact_addr,contact_bytes},{order_addr,order_bytes},contact_epoch);
        const auto admission_commands=stream.commands().size()-upload_commands;
        if(node_count<=256u && edges.size()<=256u)
            require(admission_commands==1u,
                "Compact Sc device graph dispatched more than once");
        else {
            require(admission_commands>1u,
                "Large Sc device graph bypassed parallel admission");
            std::array<bool,5> prefix_phases{};
            std::array<std::uint64_t,12> radix_groups{};
            bool first_histogram=false,final_scatter=false;
            const auto passes=SourceScDeviceIslandLayout::radix_passes(node_count);
            for(const auto& command:stream.commands()) {
                const auto* dispatch=std::get_if<DispatchCommand>(&command);
                if(!dispatch || dispatch->push_constants.size()<13u*4u)
                    continue;
                std::uint32_t phase=0u;
                std::memcpy(&phase,dispatch->push_constants.data()+12u*4u,
                            sizeof(phase));
                require(!dispatch->accesses.empty(),
                        "Large Sc admission has no phase access declaration");
                require(phase!=7u,"Radix ordering materializes identity indices");
                if(phase>=8u && phase<20u)
                    radix_groups[phase-8u]+=dispatch->groups.x;
                if(phase==8u || phase==10u+3u*(passes-1u)) {
                    const auto sort_begin=layout.response_primary;
                    const auto sort_end=layout.radix_histogram;
                    dispatch->for_each_access([&](const BufferBinding& binding,
                                                  BufferAccessExtent extent,
                                                  BufferAccess access) {
                        if(binding.slot!=3u)return;
                        const auto begin=extent.offset-binding.accessed_extent().offset;
                        if(begin>=sort_end || begin+extent.bytes<=sort_begin)return;
                        if(phase==8u)
                            throw std::runtime_error("First radix histogram reads identity storage");
                        require(access==BufferAccess::Read,
                                "Final radix scatter materializes sorted indices");
                    });
                    if(phase==8u)first_histogram=true;
                    else final_scatter=true;
                }
                if(phase>=34u && phase<=38u)
                    prefix_phases[phase-34u]=true;
            }
            require(first_histogram && final_scatter,
                    "Missing radix producer or final scatter");
            const auto numerical_items=std::uint64_t(node_count)+responses;
            const auto aligned=(numerical_items*4u+15u)&~std::uint64_t(15u);
            if(passes>1u)
                require(layout.radix_histogram-layout.response_scratch==aligned,
                        "Radix scratch retains connectivity-only indices");
            if(passes>2u)
                require(layout.response_scratch-layout.response_primary==aligned,
                        "Radix primary retains connectivity-only indices");
            for(std::uint32_t pass=0u;pass<passes;++pass) {
                const auto items=pass==0u
                    ?std::uint64_t(node_count)+edges.size():numerical_items;
                const auto groups=(items+127u)/128u;
                require(radix_groups[pass*3u]==groups &&
                        radix_groups[pass*3u+1u]==1u &&
                        radix_groups[pass*3u+2u]==groups,
                        "Radix launch extent does not match its source stream");
            }
            const bool contact_rows=sources.contact_managers!=0u;
            const std::size_t blocks=(responses+127u)/128u;
            require(prefix_phases==std::array<bool,5>{
                        contact_rows && responses!=0u &&
                            (responses<=128u || responses>512u),
                        contact_rows && responses>512u,
                        contact_rows && blocks>128u,
                        contact_rows && responses>512u,
                        contact_rows &&
                            responses>128u && responses<=512u},
                "Sc contact-prefix schedule includes unnecessary dispatches");
        }
        if(!node_count && (!edges.empty() || !touches.empty())) {
            const auto* dispatch=std::get_if<DispatchCommand>(
                &stream.commands().back());
            require(dispatch && dispatch->buffers.size()==8u &&
                    dispatch->buffers[2].buffer!=output_buffer,
                    "Nonresponding Sc node input aliases writable task output");
        }
        if(!remap.empty()) {
            require(remap.size()==node_count,
                    "Early Sc remap did not cover the stable actor slots");
            require(joint_remap.empty() || joint_row_capacity,
                    "Joint source remap requires final Dy row capacity");
            remap.insert(remap.end(),joint_remap.begin(),joint_remap.end());
            stream.queue_uploads(std::vector<SourceSapUpload>{
                {node_addr,remap.data(),remap.size()*sizeof(remap[0])}});
            stage.append_body_remap(stream,addresses,node_addr,output_addr,
                                    dispatch_addr,node_count,static_cast<std::uint32_t>(
                                        edges.size()),
                                    remap_capacity.value_or(node_count),layout,
                                    joint_row_capacity,
                                    static_cast<std::uint32_t>(
                                        joint_remap.size()),
                                    sources.contact_managers);
            if(joint_remap.empty() && edges.size()>node_count) {
                const auto* last=std::get_if<DispatchCommand>(
                    &stream.commands().back());
                require(last && last->groups.x==
                        (std::uint64_t(node_count)+127u)/128u,
                    "Contact-only numerical remap dispatched unused response tokens");
            }
        }
        std::vector<std::byte> bytes(layout.bytes);
        SourceScDeviceIslandDispatch dispatch_args{};
        const std::array<DownloadSpan,2> outputs{{
            {output_buffer,0u,bytes.data(),bytes.size()},
            {dispatch_buffer,0u,&dispatch_args,sizeof(dispatch_args)}}};
        stream.fetch(outputs);
        SourceScDeviceIslandHeader header{};
        std::memcpy(&header,bytes.data(),sizeof(header));
        const auto group_limits=source_sc_indirect_group_limits(context.device_info());
        const auto packed_count=header.dispatch_x && header.has_packed_task()
            ?(header.runnable_components/128u+
              std::uint32_t(header.runnable_components%128u!=0u)):0u;
        const auto packed_y=packed_count?1u+(packed_count-1u)/group_limits[0]:1u;
        const auto packed_x=packed_count?1u+(packed_count-1u)/packed_y:0u;
        const auto& cooperative=dispatch_args.cooperative;
        const auto& packed=dispatch_args.packed;
        require(cooperative.x==(header.packed_only()?0u:header.dispatch_x) &&
                cooperative.y==(header.packed_only()?1u:header.dispatch_y) &&
                cooperative.z==1u && packed.x==packed_x &&
                packed.y==packed_y && packed.z==1u &&
                (!header.packed_only() ||
                 (header.dispatch_x==packed.x && header.dispatch_y==packed.y)),
                "Sc numerical launch classes disagree with the admission header");
        if(actor_addr)addresses.unregister_slice(actor_addr);
        if(contact_addr)addresses.unregister_slice(contact_addr);
        if(order_addr)addresses.unregister_slice(order_addr);
        addresses.unregister_slice(dispatch_addr);
        addresses.unregister_slice(output_addr);
        addresses.unregister_slice(node_addr);
        addresses.unregister_slice(touch_addr);
        addresses.unregister_slice(edge_addr);
        require(addresses.live_allocations()==0u,
                "Device Sc island stage leaked virtual allocations");
        if(actor_buffer)context.destroy_buffer(actor_buffer);
        if(contact_buffer)context.destroy_buffer(contact_buffer);
        if(order_buffer)context.destroy_buffer(order_buffer);
        context.destroy_buffer(dispatch_buffer);
        context.destroy_buffer(output_buffer);
        context.destroy_buffer(node_buffer);
        context.destroy_buffer(touch_buffer);
        context.destroy_buffer(edge_buffer);
        std::cerr<<"Sc admission case "<<case_number<<" completed in "
                 <<std::chrono::duration<double>(Clock::now()-start).count()
                 <<" s\n";
        return DeviceResult{layout,std::move(bytes),node_count,
                            static_cast<std::uint32_t>(edges.size()),
                            sources.contact_managers,sources.edge_revision!=0u};
    };
    const auto root=[&](const auto& result,std::size_t node) {
        return load<std::uint32_t>(result.second,
            result.first.roots+node*4u);
    };
    const auto count=[&](const auto& result,std::size_t node) {
        return load<SourceScDeviceIslandCount>(result.second,
            result.first.counts+node*sizeof(SourceScDeviceIslandCount));
    };
    const auto admitted=[&](const auto& result,std::size_t edge) {
        return load<SourceScDeviceIslandAdmission>(result.second,
            result.first.admissions+
            edge*sizeof(SourceScDeviceIslandAdmission));
    };
    const auto header=[&](const auto& result) {
        return load<SourceScDeviceIslandHeader>(result.second,0u);
    };
    const auto task=[&](const auto& result,std::uint32_t root_id) {
        if(root_id>=result.node_count)
            throw std::runtime_error("Device Sc task root exceeds node view");
        const auto index=count(result,root_id).task_index;
        if(index==invalid || index>=header(result).runnable_components)
            throw std::runtime_error("Missing source device island task");
        return load<SourceScDeviceIslandTask>(result.second,
            result.first.tasks+index*sizeof(SourceScDeviceIslandTask));
    };
    const auto task_nodes=[&](const auto& result,std::uint32_t root_id) {
        const auto entry=task(result,root_id);
        return entry.body_end-entry.body_begin;
    };
    const auto task_edges=[&](const auto& result,std::uint32_t root_id) {
        const auto entry=task(result,root_id);
        return entry.descriptor_end-entry.descriptor_begin;
    };
    const auto check_task_mapping=[&](const auto& result) {
        const auto summary=header(result);
        require(summary.source_edges==result.edge_count,
                "Device Sc header omitted source admission capacity");
        std::vector<std::uint8_t> visited(summary.runnable_components,0u);
        std::uint32_t nodes=0u,edges=0u;
        std::uint32_t next_task=0u,next_response=0u,next_body=0u;
        for(std::size_t root_id=0u;
            root_id<result.node_count;++root_id) {
            // Task roots need not be numerically ordered or contiguous.
            const auto record=count(result,root_id);
            if(record.task_index==invalid)continue;
            require(record.task_index==next_task++ &&
                    record.task_index<summary.runnable_components &&
                    !visited[record.task_index],
                    "Device Sc task ordinal aliases another active component");
            visited[record.task_index]=1u;
            const auto entry=load<SourceScDeviceIslandTask>(result.second,
                result.first.tasks+
                record.task_index*sizeof(SourceScDeviceIslandTask));
            require(entry.descriptor_begin==next_response &&
                    entry.descriptor_end==next_response+record.admitted_edges &&
                    entry.partition_begin==entry.descriptor_begin &&
                    entry.partition_end==entry.descriptor_end &&
                    entry.body_begin==next_body &&
                    entry.body_end==next_body+record.responding_nodes &&
                    entry.position_iterations==record.position_iterations &&
                    entry.velocity_iterations==record.velocity_iterations &&
                    entry.error==0u,
                    "Device Sc root-to-task mapping or response prefix is invalid");
            next_response+=record.admitted_edges;
            next_body+=record.responding_nodes;
            nodes+=record.responding_nodes;
            edges+=record.admitted_edges;
        }
        require(nodes==summary.responding_nodes &&
                edges==summary.admitted_edges &&
                next_response==summary.admitted_edges &&
                next_body==summary.responding_nodes &&
                std::all_of(visited.begin(),visited.end(),
                            [](std::uint8_t v){return v!=0u;}),
                "Device Sc runnable task mapping has a missing component");
        std::vector<std::pair<std::uint32_t,std::uint32_t>> expected_bodies{};
        for(std::uint32_t node=0u;node<result.node_count;++node) {
            const auto owner=root(result,node);
            if(owner<result.node_count &&
               count(result,owner).task_index!=invalid)
                expected_bodies.emplace_back(owner,node);
        }
        std::stable_sort(expected_bodies.begin(),expected_bodies.end(),
            [](const auto& a,const auto& b){return a.first<b.first;});
        require(expected_bodies.size()==summary.responding_nodes,
                "Device Sc body prefix disagrees with responding nodes");
        for(std::size_t i=0u;i<expected_bodies.size();++i)
            require(load<std::uint32_t>(result.second,
                        result.first.body_order+i*4u)==expected_bodies[i].second,
                    "Device Sc body scatter reordered a solver node");
        std::vector<std::pair<std::uint32_t,std::uint32_t>> expected{};
        for(std::uint32_t edge=0u;edge<result.edge_count;++edge) {
            const auto record=admitted(result,edge);
            if(record.island_root==invalid ||
               (record.kind&source_sc_device_island_no_response_bit)!=0u ||
               count(result,record.island_root).task_index==invalid)
                continue;
            expected.emplace_back(record.island_root,edge);
        }
        std::stable_sort(expected.begin(),expected.end(),
            [&](const auto& a,const auto& b) {
                if(a.first!=b.first)return a.first<b.first;
                const bool jointA=(admitted(result,a.second).kind&
                    source_sc_device_island_joint_bit)!=0u;
                const bool jointB=(admitted(result,b.second).kind&
                    source_sc_device_island_joint_bit)!=0u;
                return jointA && !jointB;
            });
        require(expected.size()==summary.admitted_edges,
                "Device Sc response count disagrees with source admissions");
        std::vector<std::uint32_t> contact_bits(
            (result.first.body_admissions-result.first.contact_admissions)/4u,0u);
        for(std::size_t i=0u;i<expected.size();++i) {
            const auto edge=expected[i].second;
            const auto record=admitted(result,edge);
            const auto tag=(record.kind&source_sc_device_island_joint_bit)==0u
                ?0xc0000000u:
                ((record.kind&source_sc_device_island_device_joint_bit)!=0u
                    ?0x80000000u:0u);
            const auto observed=load<std::uint32_t>(
                result.second,result.first.response_order+i*4u);
            const auto token=load<std::uint32_t>(
                result.second,result.first.response_tokens+i*4u);
            const auto source=result.stable_contact_tokens && tag==0xc0000000u
                ?record.edge_index:record.source_index;
            if(observed!=edge || token!=(tag|source))
                throw std::runtime_error(
                    "Device Sc response mismatch at " +
                    std::to_string(i) + ": edge=" +
                    std::to_string(observed) + ", expected=" +
                    std::to_string(edge) + ", token=" +
                    std::to_string(token));
            if((record.kind&source_sc_device_island_joint_bit)==0u) {
                const auto owner=result.first.edge_contact_admission?record.edge_index:record.source_index;
                contact_bits[owner/32u]|=1u<<(owner%32u);
            }
        }
        for(std::size_t word=0u;word<contact_bits.size();++word)
            require(load<std::uint32_t>(result.second,
                        result.first.contact_admissions+word*4u)==
                        contact_bits[word],
                "Device Sc contact admission lost stable candidate ownership");
    };
    const auto no_errors=[&](const auto& result) {
        const auto errors=load<std::uint32_t>(result.second,0u);
        if(errors!=0u)
            throw std::runtime_error(
                "Device accurate island rejected valid source topology: error=" +
                    std::to_string(errors));
    };

    for(const std::uint32_t nodes:{3u,257u}) {
        // Sparse authored actor slots project into the same compact graph
        // on both admission schedules. Touch changes retain the projection;
        // replacing membership at equal capacity must rebuild it.
        std::vector<fyzz::BodyId> ids{201u,57u,9u};
        while(ids.size()<nodes)ids.push_back(201u+3u*static_cast<std::uint32_t>(ids.size()-2u));
        if(nodes>3u)std::iter_swap(ids.end()-2,ids.end()-1);
        SourceScDeviceIslandSources sources{};
        sources.contact_managers=2u;
        sources.pcm_capacity.sources=2u;
        sources.edge_revision=1u;
        sources.actor_ids=ids;
        sources.actor_slot_end=*std::max_element(ids.begin(),ids.end())+1u;
        std::vector<SourceScDeviceIslandEdge> edges{
            {65u,201u,57u,0u,0u},{1u,57u,9u,1u,0u}};
        const std::vector<std::uint32_t> flags;
        std::vector<std::uint32_t> words(sources.actor_slot_end,0u);
        for(const auto id:ids)words[id]=4u|(1u<<16u)|(1u<<18u)|
            fyzz::native::gpu_dy_candidate_response_bit|
            fyzz::native::gpu_dy_candidate_active_bit;
        const auto next=[&](const DeviceResult* previous,bool retained,
                            std::array<std::uint32_t,2> touches) {
            std::vector<std::uint32_t> history(66u,0u);
            for(std::size_t i=0u;i<edges.size();++i)
                history[edges[i].edge_index]=touches[i];
            return evaluate(nodes,edges,std::move(history),flags,{},sources,
                {},std::nullopt,{},0u,previous,retained,words);
        };
        const auto initial=next(nullptr,false,{0x10101u,0x10101u});
        no_errors(initial);
        check_task_mapping(initial);
        require(root(initial,2u)==0u &&
                task(initial,0u).position_iterations==4u &&
                task(initial,0u).velocity_iterations==0u &&
                admitted(initial,0u).source_index==0u &&
                admitted(initial,0u).edge_index==65u &&
                admitted(initial,1u).source_index==1u &&
                admitted(initial,1u).edge_index==1u &&
                admitted(initial,1u).node_a==1u &&
                admitted(initial,1u).node_b==2u,
                "Stable actor endpoints were not projected into device ordinals");
        // Rebuild a projection with unchanged topology, then retain it
        // across a physical-touch change.
        words[ids[1]]=8u|(3u<<8u)|(1u<<16u)|(1u<<18u)|
            fyzz::native::gpu_dy_candidate_response_bit|
            fyzz::native::gpu_dy_candidate_active_bit;
        const auto projected=next(&initial,false,{0x10101u,0x10101u});
        no_errors(projected);
        check_task_mapping(projected);
        require(header(projected).connectivity_reused==1u &&
                header(projected).ordering_reused() &&
                task(projected,0u).position_iterations==8u &&
                task(projected,0u).velocity_iterations==3u,
                "Actor projection rebuild lost current resident iteration counts");
        const auto retained=next(&projected,true,{0x10101u,0x10000u});
        no_errors(retained);
        check_task_mapping(retained);
        require(root(retained,2u)==2u &&
                admitted(retained,1u).node_b==2u,
                "Retained endpoint projection lost physical touch changes");
        edges[1].edge_index=3u;
        edges[1].node_b=201u;
        const auto replaced=next(&retained,false,{0x10101u,0x10101u});
        no_errors(replaced);
        check_task_mapping(replaced);
        require(root(replaced,2u)==2u &&
                admitted(replaced,1u).edge_index==3u &&
                admitted(replaced,1u).node_a==1u &&
                admitted(replaced,1u).node_b==0u,
                "Replaced stable endpoint retained its old device ordinal");
        // A retired identity must not inherit a different actor's
        // ordinal from a previous use of the shared remap scratch.
        words[58u]=words[ids[1]];
        ids[1]=58u;
        const auto missing=next(&replaced,false,{0x10101u,0x10101u});
        require((header(missing).errors&2u)!=0u &&
                header(missing).dispatch_x==0u,
                "Absent stable endpoint acquired another actor's ordinal");
    }

    for(const std::uint32_t nodes:{3u,257u}) {
        const std::vector<SourceScDeviceIslandEdge> edges{
            {0u,0u,1u,0u,0u},
            {1u,1u,2u,1u,0u}};
        constexpr auto active=source_sc_device_island_active_bit;
        const std::vector<std::uint32_t> flags(nodes,4u|active);
        const auto next=[&](const DeviceResult* previous,
                const std::vector<SourceScDeviceIslandEdge>& input,
                std::vector<std::uint32_t> touches,
                std::vector<std::uint32_t> words) {
            return evaluate(nodes,input,std::move(touches),std::move(words),
                            {},std::nullopt,{},std::nullopt,{},0u,previous);
        };
        const auto initial=next(nullptr,edges,{0x10101u,0x10101u},flags);
        no_errors(initial);
        auto changed_iterations=flags;
        changed_iterations[0]=8u|active;
        const auto stable=next(&initial,edges,{0x10201u,0x10101u},
                               changed_iterations);
        no_errors(stable);
        check_task_mapping(stable);
        require(header(stable).connectivity_reused==1u &&
                header(stable).ordering_reused() &&
                header(stable).task_ranges_reused() &&
                root(stable,2u)==0u && task(stable,0u).position_iterations==8u,
                "Stable roots did not retain current numerical admission");
        const auto split=next(&stable,edges,{0x10201u,0x10000u},flags);
        no_errors(split);
        check_task_mapping(split);
        require(header(split).connectivity_reused==0u &&
                !header(split).ordering_reused() &&
                !header(split).task_ranges_reused() && root(split,2u)==2u,
                "Lost physical bridge retained a stale component");
        const auto joined=next(&split,edges,{0x10101u,0x10101u},flags);
        no_errors(joined);
        require(header(joined).connectivity_reused==0u && root(joined,2u)==0u,
                "New physical bridge retained separate roots");
        auto changed_edges=edges;
        changed_edges[1].node_a=0u;
        changed_edges[1].node_b=1u;
        const auto replaced=next(&joined,changed_edges,{0x10101u,0x10101u},flags);
        no_errors(replaced);
        require(header(replaced).connectivity_reused==0u &&
                root(replaced,2u)==2u,
                "Endpoint replacement retained a stale root");
        auto nonresponding=flags;
        nonresponding[1]|=source_sc_device_island_nonresponding_bit;
        const auto changed_body=next(&joined,edges,{0x10101u,0x10101u},
                                     nonresponding);
        no_errors(changed_body);
        require(header(changed_body).connectivity_reused==0u &&
                root(changed_body,2u)==2u,
                "Nonresponding endpoint bridged retained components");
        // Equal body counts do not establish equal membership.
        std::vector<std::uint32_t> one_active(nodes,4u);
        one_active[0u]|=active;
        const auto first_body=next(nullptr,edges,{0x10000u,0x10000u},one_active);
        no_errors(first_body);
        one_active[0u]=4u;
        one_active[2u]|=active;
        const auto moved=next(&first_body,edges,{0x10000u,0x10000u},one_active);
        no_errors(moved);
        check_task_mapping(moved);
        require(header(moved).connectivity_reused==1u &&
                !header(moved).ordering_reused() &&
                !header(moved).task_ranges_reused() &&
                header(moved).responding_nodes==1u &&
                load<std::uint32_t>(moved.second,moved.first.body_order)==2u,
                "Equal counts retained the wrong active source body");

        // Response ownership can change without changing any union.
        // Roots stay valid; numerical membership and ordering do not.
        auto isolated_nonresponding=one_active;
        isolated_nonresponding[2u]|=source_sc_device_island_nonresponding_bit;
        const auto isolated=next(&moved,edges,{0x10000u,0x10000u},
                                 isolated_nonresponding);
        no_errors(isolated);
        check_task_mapping(isolated);
        require(header(isolated).connectivity_reused==1u &&
                !header(isolated).ordering_reused() &&
                !header(isolated).task_ranges_reused() &&
                header(isolated).responding_nodes==0u &&
                root(isolated,2u)==2u,
                "Isolated response change invalidated roots or retained a task");
        const auto responding=next(&isolated,edges,{0x10000u,0x10000u},
                                   one_active);
        no_errors(responding);
        check_task_mapping(responding);
        require(header(responding).connectivity_reused==1u &&
                !header(responding).ordering_reused() &&
                !header(responding).task_ranges_reused() &&
                header(responding).responding_nodes==1u &&
                load<std::uint32_t>(responding.second,responding.first.body_order)==2u,
                "Isolated response restoration changed connectivity or membership");
    }

    {
        constexpr std::uint32_t nodes=385u;
        std::vector<SourceScDeviceIslandEdge> edges;
        std::vector<std::uint32_t> touches(nodes-1u,0x10101u);
        const std::vector<std::uint32_t> flags(nodes,
            4u|source_sc_device_island_active_bit);
        for(std::uint32_t i=0u;i<nodes-1u;++i)
            edges.push_back({i,i,i+1u,i,0u});
        const auto next=[&](const DeviceResult* previous) {
            return evaluate(nodes,edges,touches,flags,{},std::nullopt,{},
                            std::nullopt,{},0u,previous);
        };
        auto initial=next(nullptr);
        no_errors(initial);
        // Dy replaces the reserved partition end with its exact color
        // count. Reused admission must restore the numerical reservation.
        const std::uint32_t consumed_partition_end=2u;
        std::memcpy(initial.second.data()+initial.first.tasks+
                        offsetof(SourceScDeviceIslandTask,partition_end),
                    &consumed_partition_end,sizeof(consumed_partition_end));
        const auto stable=next(&initial);
        no_errors(stable);
        check_task_mapping(stable);
        require(header(stable).connectivity_reused==1u &&
                header(stable).ordering_reused() &&
                header(stable).task_ranges_reused() &&
                header(stable).runnable_components==1u,
                "Parallel connectivity did not retain a stable chain");
        touches[192u]=0x10000u;
        const auto split=next(&stable);
        no_errors(split);
        check_task_mapping(split);
        require(header(split).connectivity_reused==0u &&
                !header(split).task_ranges_reused() &&
                header(split).runnable_components==2u &&
                root(split,384u)==193u,
                "Parallel connectivity did not split a retired bridge");
        const auto stable_split=next(&split);
        no_errors(stable_split);
        check_task_mapping(stable_split);
        require(header(stable_split).connectivity_reused==1u &&
                header(stable_split).ordering_reused() &&
                header(stable_split).task_ranges_reused() &&
                header(stable_split).runnable_components==2u,
                "Parallel connectivity did not retain split components");
        touches[192u]=0x10101u;
        const auto joined=next(&stable_split);
        no_errors(joined);
        check_task_mapping(joined);
        require(header(joined).connectivity_reused==0u &&
                root(joined,384u)==0u &&
                header(joined).runnable_components==1u,
                "Parallel connectivity did not reconnect a physical bridge");
    }

    // PCM and CPU Gu retain exact extents; only materialized normals
    // advance the numerical prefix in compact and parallel admission.
    for(const std::uint32_t nodes:{1u,2u,257u,384u,512u,513u,1024u}) {
        std::vector<SourceScDeviceIslandEdge> edges;
        std::vector<std::uint32_t> touches;
        edges.reserve(nodes);
        touches.reserve(nodes);
        const auto count=[&](std::uint32_t source) {
            return (source&1u)!=0u
                ?(source==255u?255u:1u+source%19u)
                :1u+source%4u;
        };
        for(std::uint32_t i=0u;i<nodes;++i) {
            edges.push_back({i,i,invalid,i,0u});
            const auto producer=(i&1u)!=0u?0x20000u:0x10000u;
            touches.push_back(producer|(count(i)<<8u)|1u);
        }
        const std::vector<std::uint32_t> flags(
            nodes,4u|source_sc_device_island_active_bit);
        const auto result=evaluate(nodes,edges,touches,flags);
        no_errors(result);
        check_task_mapping(result);
        require(header(result).admitted_edges==nodes,
                "Device Sc numerical extent omitted a live contact source");
        std::uint32_t expected_prefix=0u,expected_publication=0u,expected_pcm=0u;
        for(std::uint32_t i=0u;i<nodes;++i) {
            const auto source=load<std::uint32_t>(
                result.second,result.first.response_order+i*4u);
            const auto extent=load<std::uint32_t>(
                result.second,result.first.response_extents+i*4u);
            const auto prefix=load<std::uint32_t>(
                result.second,result.first.response_prefixes+i*12u);
            const auto publication=load<std::uint32_t>(
                result.second,result.first.response_prefixes+i*12u+4u);
            const auto pcm_slot=load<std::uint32_t>(
                result.second,result.first.response_prefixes+i*12u+8u);
            const auto contacts=count(source);
            const bool pcm=(source&1u)==0u;
            const bool local=pcm || contacts==1u;
            const auto expected_extent=0x80000000u|contacts|
                (local?0x40000000u:0u)|(pcm?0x20000000u:0u);
            if(source>=nodes || extent!=expected_extent || prefix!=expected_prefix ||
               publication!=expected_publication || pcm_slot!=expected_pcm)
                throw std::runtime_error(
                    "Device Sc numerical extent or contact prefix mismatch: nodes="+
                    std::to_string(nodes)+" source="+std::to_string(source)+
                    " extent="+std::to_string(extent)+
                    " expected_extent="+std::to_string(expected_extent)+
                    " prefix="+std::to_string(prefix)+
                    " expected_prefix="+std::to_string(expected_prefix));
            if(!local)expected_prefix+=contacts;
            expected_publication+=contacts;
            expected_pcm+=pcm;
        }
        require(load<std::uint32_t>(result.second,result.first.contact_publication_count)==
                    expected_publication,
                "Sc terminal normal-publication count differs from its exact prefix");
    }
    // A large candidate graph can have few possible responses, and
    // physical touch can reduce the numerical scan further.
    for(const std::uint32_t capacity:{0u,1u,128u,129u,512u,513u,1024u}) {
        constexpr std::uint32_t nodes=1024u;
        std::vector<SourceScDeviceIslandEdge> edges;
        std::vector<std::uint32_t> touches(nodes,0u);
        for(std::uint32_t i=0u;i<nodes;++i) {
            const bool responds=i<capacity;
            edges.push_back({i,i,invalid,i,responds?0u:
                source_sc_device_island_no_response_bit});
            if(!responds || i%127u==0u)
                touches[i]=0x20201u;
        }
        const std::vector<std::uint32_t> flags(nodes,
            4u|source_sc_device_island_active_bit|
            source_sc_device_island_contact_task_bit);
        const auto result=evaluate(nodes,edges,touches,flags);
        no_errors(result);
        check_task_mapping(result);
        const auto expected=capacity?(capacity-1u)/127u+1u:0u;
        require(header(result).admitted_edges==expected &&
                result.first.response_capacity==capacity,
                "Sc response extent followed connectivity-only edges");
        const auto aligned=(std::size_t(capacity)*4u+15u)&~std::size_t(15u);
        require(result.first.body_order-result.first.response_order==aligned &&
                result.first.response_tokens-result.first.body_order==
                    ((std::size_t(nodes)*4u+15u)&~std::size_t(15u)) &&
                result.first.response_extents-result.first.response_tokens==aligned &&
                result.first.response_prefixes-result.first.response_extents==aligned &&
                result.first.contact_admissions-result.first.response_prefixes==
                    ((std::size_t(capacity)*12u+15u)&~std::size_t(15u)),
                "Sc numerical response storage retained candidate capacity");
        require(load<std::uint32_t>(result.second,result.first.contact_publication_count)==
                    expected*2u,
                "Sc terminal normal-publication count retained dormant responses");
        for(std::uint32_t i=0u;i<expected;++i) {
            require(load<std::uint32_t>(result.second,
                        result.first.response_order+i*4u)==i*127u &&
                    load<std::uint32_t>(result.second,
                        result.first.response_prefixes+i*12u)==i*2u &&
                    load<std::uint32_t>(result.second,
                        result.first.response_prefixes+i*12u+4u)==i*2u,
                    "Sparse Sc numerical prefix lost admitted rows");
        }
    }
    // One-point contacts in a coupled island require physical rows.
    // An independent one-point response consumes no prefix space.
    for(const std::uint32_t nodes:{3u,513u}) {
        const std::vector<SourceScDeviceIslandEdge> edges{
            {0u,0u,invalid,0u,0u},
            {1u,0u,1u,1u,0u},
            {2u,2u,invalid,2u,0u}
        };
        const std::vector<std::uint32_t> flags(
            nodes,4u|source_sc_device_island_active_bit);
        const auto result=evaluate(nodes,edges,{0x10101u,0x20101u,0x10101u},flags);
        no_errors(result);
        check_task_mapping(result);
        require(header(result).admitted_edges==3u,
                "Mixed normal ownership omitted a response");
        for(std::uint32_t i=0u;i<3u;++i) {
            const auto source=load<std::uint32_t>(
                result.second,result.first.response_order+i*4u);
            const auto extent=load<std::uint32_t>(
                result.second,result.first.response_extents+i*4u);
            const auto prefix=load<std::uint32_t>(
                result.second,result.first.response_prefixes+i*12u);
            require(source==i && extent==(i==2u?0xe0000001u:i==0u?0xa0000001u:0x80000001u) &&
                    prefix==i &&
                    load<std::uint32_t>(result.second,
                        result.first.response_prefixes+i*12u+4u)==i,
                    "Coupled normals lost their materialized or publication prefix");
        }
    }
    {
        const std::vector<SourceScDeviceIslandEdge> edge{{
            0u,0u,invalid,0u,0u
        }};
        const auto invalid_extent=evaluate(
            1u,edge,{0x10000u|(5u<<8u)|1u},
            {4u|source_sc_device_island_active_bit});
        require((header(invalid_extent).errors&256u)!=0u &&
                header(invalid_extent).dispatch_x==0u,
                "Sc admitted an invalid resident PCM contact extent");
    }

    // The compact one-dispatch path and the larger parallel path must
    // preserve exactly the same canonical joint-chain task layout.
    for(const std::uint32_t nodes:{32u,33u,64u,65u,128u,129u}) {
        std::vector<SourceScDeviceIslandEdge> chain_edges;
        for(std::uint32_t i=1u;i<nodes;++i)
            chain_edges.push_back({
                100u+i,i,i-1u,i-1u,source_sc_device_island_joint_bit});
        const std::vector<std::uint32_t> flags(
            nodes,4u|source_sc_device_island_active_bit);
        const auto result=evaluate(nodes,chain_edges,{},flags);
        no_errors(result);
        check_task_mapping(result);
        require(header(result).runnable_components==1u &&
                header(result).responding_nodes==nodes &&
                header(result).admitted_edges==nodes-1u &&
                header(result).dispatch_x==1u &&
                task_nodes(result,0u)==nodes &&
                task_edges(result,0u)==nodes-1u,
            "Compact and parallel Sc island admission disagree at graph limit");
    }
    // Large joint-only graphs retain their device task and response
    // ordering without allocating numerical contact rows.
    for(const std::uint32_t edge_count:{257u,513u}) {
        std::vector<SourceScDeviceIslandEdge> joints;
        joints.reserve(edge_count);
        for(std::uint32_t i=0u;i<edge_count;++i)
            joints.push_back({
                1000u+i,0u,1u,i,source_sc_device_island_joint_bit});
        const auto result=evaluate(
            2u,joints,{},{
                4u|source_sc_device_island_active_bit,4u});
        no_errors(result);
        check_task_mapping(result);
        require(header(result).runnable_components==1u &&
                header(result).responding_nodes==2u &&
                header(result).admitted_edges==edge_count &&
                task_nodes(result,0u)==2u &&
                task_edges(result,0u)==edge_count,
            "Joint-only parallel admission lost its response range");
    }
    // An edge-heavy single component crosses the direct-admission
    // boundary without changing numerical source or response ordering.
    for(const std::uint32_t edges_count:{64u,65u,128u,129u}) {
        std::vector<SourceScDeviceIslandEdge> joint_edges;
        joint_edges.reserve(edges_count);
        for(std::uint32_t i=0u;i<edges_count;++i)
            joint_edges.push_back({
                200u+i,0u,invalid,i,source_sc_device_island_joint_bit});
        const auto result=evaluate(1u,joint_edges,{},
            {4u|source_sc_device_island_active_bit});
        no_errors(result);
        check_task_mapping(result);
        require(header(result).runnable_components==1u &&
                header(result).responding_nodes==1u &&
                header(result).admitted_edges==edges_count &&
                task_edges(result,0u)==edges_count,
            "Compact and parallel Sc edge admission differ at graph limit");
    }

    // Near the workgroup limit, source contact and joint rows remain
    // in their distinct typed ordinal spaces and joint-first Dy order.
    for(const std::uint32_t edge_count:{128u,129u}) {
        std::vector<SourceScDeviceIslandEdge> mixed;
        mixed.reserve(edge_count);
        std::vector<std::uint32_t> touching((edge_count+1u)/2u,1u);
        std::uint32_t excluded=0u;
        for(std::uint32_t i=0u;i<edge_count;++i) {
            const bool joint=(i&1u)!=0u;
            const bool no_response=!joint && i%8u==0u;
            excluded+=no_response?1u:0u;
            const auto source=i/2u;
            mixed.push_back({
                joint?500u+i:source,0u,invalid,source,
                joint?source_sc_device_island_joint_bit:
                    (no_response?source_sc_device_island_no_response_bit:0u)});
        }
        const auto result=evaluate(1u,mixed,touching,
            {4u|source_sc_device_island_active_bit});
        no_errors(result);
        check_task_mapping(result);
        require(header(result).runnable_components==1u &&
                header(result).admitted_edges==edge_count-excluded &&
                task_edges(result,0u)==edge_count-excluded,
            "Device Sc typed response admission changed at workgroup limit");
    }

    // Pre-witness actor identities retain no numerical tasks for
    // non-touching candidates, and remap only admitted bodies to Dy rows.
    const std::vector<SourceScDeviceIslandEdge> early_contacts{
        {0u,1u,invalid,0u,0u},
        {1u,3u,invalid,1u,source_sc_device_island_reverse_contact_bit}};
    const auto candidate_word=source_sc_device_island_active_bit|
        source_sc_device_island_contact_task_bit|0x104u;
    const std::vector<std::uint32_t> candidate_nodes{
        source_sc_device_island_nonresponding_bit|
            source_sc_device_island_contact_task_bit,
        candidate_word,
        source_sc_device_island_nonresponding_bit|
            source_sc_device_island_contact_task_bit,
        candidate_word};
    const std::vector<std::uint32_t> dense_rows{
        invalid,0u,invalid,1u};
    auto missing=evaluate(4u,early_contacts,{0u,0u},candidate_nodes);
    no_errors(missing);
    require(header(missing).runnable_components==0u &&
            header(missing).admitted_edges==0u,
        "Early Sc admitted empty PCM candidates as numerical tasks");
    auto admitted_early=evaluate(4u,early_contacts,{1u,1u},
        candidate_nodes,{},std::nullopt,dense_rows);
    no_errors(admitted_early);
    require(header(admitted_early).runnable_components==2u &&
            header(admitted_early).responding_nodes==2u &&
            header(admitted_early).admitted_edges==2u &&
            load<std::uint32_t>(admitted_early.second,
                admitted_early.first.body_order)==0u &&
            load<std::uint32_t>(admitted_early.second,
                admitted_early.first.body_order+4u)==1u,
        "Pre-witness Sc actor IDs were not remapped to dense Dy solver rows");
    const std::vector<std::uint32_t> sparse_rows{
        invalid,7u,invalid,12u};
    auto sparse_remap=evaluate(4u,early_contacts,{1u,1u},
        candidate_nodes,{},std::nullopt,sparse_rows,16u);
    no_errors(sparse_remap);
    require(load<std::uint32_t>(sparse_remap.second,
                sparse_remap.first.body_order)==7u &&
            load<std::uint32_t>(sparse_remap.second,
                sparse_remap.first.body_order+4u)==12u,
        "Early Sc remap incorrectly bounded Dy rows by compact node count");
    const std::vector<SourceScDeviceIslandEdge> early_joint_contacts{
        {2u,1u,invalid,0u,17u},
        {1u,3u,invalid,0u,0u}};
    const std::vector<std::uint32_t> joint_rows{17u};
    auto mapped_joints=evaluate(4u,early_joint_contacts,{0u,1u,0u},
        candidate_nodes,{},std::nullopt,dense_rows,4u,joint_rows,24u);
    no_errors(mapped_joints);
    require(header(mapped_joints).admitted_edges==2u &&
            load<std::uint32_t>(mapped_joints.second,
                mapped_joints.first.response_tokens)==0x80000011u &&
            load<std::uint32_t>(mapped_joints.second,
                mapped_joints.first.response_tokens+4u)==0xc0000000u,
        "Early Sc joint token did not resolve to its final Dy row");
    auto rejected_joint=evaluate(4u,early_joint_contacts,{0u,1u,0u},
        candidate_nodes,{},std::nullopt,dense_rows,4u,{24u},24u);
    require((header(rejected_joint).errors&512u)!=0u,
        "Early Sc accepted an out-of-bounds prepared joint row");
    auto invalid_rows=evaluate(4u,early_contacts,{1u,1u},
        candidate_nodes,{},std::nullopt,
        std::vector<std::uint32_t>(4u,invalid));
    require((header(invalid_rows).errors&512u)!=0u,
        "Early Sc accepted a solver body without a final Dy row");

    // Edge limits must preserve typed source order across several
    // disconnected roots, including omitted contact responses.
    for(const std::uint32_t edge_count:{128u,129u}) {
        constexpr std::uint32_t nodes=16u;
        std::vector<SourceScDeviceIslandEdge> mixed;
        std::vector<std::uint32_t> touching(edge_count,1u);
        std::vector<std::uint32_t> flags(nodes,0x104u);
        for(std::uint32_t node=0u;node<nodes;node+=2u)
            flags[node]|=source_sc_device_island_active_bit;
        mixed.reserve(edge_count);
        std::uint32_t excluded=0u;
        for(std::uint32_t i=0u;i<edge_count;++i) {
            const bool joint=(i&1u)!=0u;
            const bool no_response=!joint && i%16u==0u;
            excluded+=no_response?1u:0u;
            const auto first=2u*((i/2u)%8u);
            const std::uint32_t kind=joint
                ?source_sc_device_island_joint_bit |
                    (i%4u==1u?source_sc_device_island_device_joint_bit:0u)
                :(no_response?source_sc_device_island_no_response_bit:0u);
            mixed.push_back({
                joint?500u+i:i,first,first+1u,i,kind});
        }
        const auto result=evaluate(nodes,mixed,touching,flags);
        no_errors(result);
        check_task_mapping(result);
        require(header(result).runnable_components==8u &&
                header(result).responding_nodes==nodes &&
                header(result).admitted_edges==edge_count-excluded,
            "Device Sc split-island response order changed at edge limit");
    }

    // Dense all-contact components retain their device source tokens;
    // only their compact ActorIDs require the final Dy body-row remap.
    constexpr std::uint32_t contact_only_edges=129u;
    std::vector<SourceScDeviceIslandEdge> contact_graph;
    contact_graph.reserve(contact_only_edges);
    for(std::uint32_t i=0u;i<contact_only_edges;++i)
        contact_graph.push_back({i,0u,1u,i,0u});
    const std::vector<std::uint32_t> contact_rows{9u,11u};
    const auto contact_remap=evaluate(
        2u,contact_graph,std::vector<std::uint32_t>(contact_only_edges,1u),
        {0x10104u,0x104u},{},std::nullopt,contact_rows,16u);
    no_errors(contact_remap);
    require(header(contact_remap).runnable_components==1u &&
            header(contact_remap).admitted_edges==contact_only_edges &&
            load<std::uint32_t>(contact_remap.second,
                contact_remap.first.body_order)==9u &&
            load<std::uint32_t>(contact_remap.second,
                contact_remap.first.body_order+4u)==11u,
        "Dense contact-only admission lost its mapped body rows");
    for(std::uint32_t i=0u;i<contact_only_edges;++i)
        require(load<std::uint32_t>(contact_remap.second,
                    contact_remap.first.response_tokens+i*4u)==
                    (0xc0000000u|i),
            "Contact-only remap altered a resident contact source token");

    std::vector<SourceScDeviceIslandEdge> edges{
        {0u,0u,1u,10u,0u}, // Contact: found
        {31u,1u,2u,11u,source_sc_device_island_joint_bit|
            source_sc_device_island_device_joint_bit}, // Device 1D row
        {1u,2u,3u,12u,0u}, // Contact: separated
        {2u,4u,5u,13u,0u}, // Independent touching island
        {32u,3u,invalid,14u,1u}, // Joint to static body
        {3u,invalid,6u,15u,0u}, // Contact with kinematic body
        {33u,invalid,invalid,16u,1u}, // Nonresponding pair
        {4u,0u,2u,17u,0u}, // Inactive chord
        {5u,2u,0u,18u,0u}  // Active redundant chord
    };
    // Device numeric order must place source 1D descriptors before
    // contacts even when Sc's input graph interleaves both kinds.
    const std::vector<SourceScDeviceIslandEdge> interleaved{
        {0u,0u,1u,40u,0u},
        {31u,0u,1u,20u,source_sc_device_island_joint_bit},
        {1u,1u,0u,41u,0u},
        {32u,1u,0u,19u,source_sc_device_island_joint_bit|
                          source_sc_device_island_device_joint_bit}
    };
    auto ordered=evaluate(2u,interleaved,{1u,1u}, {0x10000u|0x104u,0x104u});
    no_errors(ordered);
    check_task_mapping(ordered);
    for(std::uint32_t i=0u;i<4u;++i)
        require(load<std::uint32_t>(ordered.second,
                    ordered.first.response_order+i*4u)==
                    std::array<std::uint32_t,4>{1u,3u,0u,2u}[i],
                "Device Sc numerical admission did not place joints first");

    // PxRigidDynamic permits zero requested velocity iterations; the
    // mandatory final velocity/writeback pass is a Dy solver rule,
    // not an Sc admission restriction.
    const auto zero_velocity=evaluate(1u,{}, {},
        {4u|source_sc_device_island_active_bit});
    no_errors(zero_velocity);
    check_task_mapping(zero_velocity);
    require(header(zero_velocity).runnable_components==1u &&
            task(zero_velocity,0u).position_iterations==4u &&
            task(zero_velocity,0u).velocity_iterations==0u,
            "Device Sc rejected a valid zero-velocity iteration body");

    // In the small direct-scatter path, nonzero component roots must
    // decode the same three-way key as radix-sorted components.
    const std::vector<SourceScDeviceIslandEdge> split_types{
        {0u,0u,1u,3u,0u},
        {31u,0u,1u,2u,source_sc_device_island_joint_bit},
        {1u,2u,3u,7u,0u},
        {32u,3u,2u,6u,source_sc_device_island_joint_bit}
    };
    auto direct_split=evaluate(4u,split_types,{1u,1u},
        {0x10104u,0x104u,0x10104u,0x104u});
    no_errors(direct_split);
    check_task_mapping(direct_split);
    require(header(direct_split).runnable_components==2u &&
            task(direct_split,0u).descriptor_begin==0u &&
            task(direct_split,2u).descriptor_begin==2u &&
            load<std::uint32_t>(direct_split.second,
                direct_split.first.response_order+0u)==1u &&
            load<std::uint32_t>(direct_split.second,
                direct_split.first.response_order+4u)==0u &&
            load<std::uint32_t>(direct_split.second,
                direct_split.first.response_order+8u)==3u &&
            load<std::uint32_t>(direct_split.second,
                direct_split.first.response_order+12u)==2u,
        "Device Sc direct scatter misdecoded a nonzero island root");

    // An otherwise valid connected graph must not launch Dy with a
    // token that exceeds its *own* numerical table. Contact managers,
    // device-authored rows and full joint descriptors have independent
    // ordinal spaces even when they occur in the same island.
    const std::vector<std::uint32_t> typed_flags{
        0x10104u,0x104u
    };
    const auto bad_manager=evaluate(2u,interleaved,{1u,1u},
        typed_flags,{},SourceScDeviceIslandSources{41u,20u,21u});
    const auto bad_joint_row=evaluate(2u,interleaved,{1u,1u},
        typed_flags,{},SourceScDeviceIslandSources{42u,19u,21u});
    const auto bad_full_joint=evaluate(2u,interleaved,{1u,1u},
        typed_flags,{},SourceScDeviceIslandSources{42u,20u,20u});
    for(const auto* result:{&bad_manager,&bad_joint_row,&bad_full_joint})
        require((header(*result).errors&64u)!=0u &&
                header(*result).runnable_components==0u &&
                header(*result).dispatch_x==0u,
                "Device Sc accepted an out-of-range typed Dy source token");

    // A broadphase overlap without physical touch is not a solver
    // constraint. It has no Dy source record and must not invalidate
    // otherwise runnable independent bodies. The same source identity
    // becomes mandatory as soon as the contact physically touches.
    const std::vector<SourceScDeviceIslandEdge> separated_contact{
        {0u,0u,1u,invalid,0u}
    };
    const std::vector<std::uint32_t> separate_flags{0x10104u,0x104u};
    auto no_touch_source=evaluate(2u,separated_contact,{0u},
        separate_flags,{},SourceScDeviceIslandSources{});
    no_errors(no_touch_source);
    check_task_mapping(no_touch_source);
    require(root(no_touch_source,0u)!=root(no_touch_source,1u) &&
            header(no_touch_source).runnable_components==1u &&
            header(no_touch_source).admitted_edges==0u &&
            admitted(no_touch_source,0u).island_root==invalid,
            "Inactive contact incorrectly required a Dy numerical record");
    auto touching_missing_source=evaluate(2u,separated_contact,{1u},
        separate_flags,{0u},SourceScDeviceIslandSources{});
    require((header(touching_missing_source).errors&64u)!=0u &&
            header(touching_missing_source).dispatch_x==0u,
            "Touching contact admitted a missing numerical source record");

    // Response-disabled physical connectivity still admits every
    // responding body, even without a numerical source-table entry.
    // Its token is never consumed by Dy.
    auto connectivity_only=evaluate(2u,{
        {0u,0u,1u,invalid,source_sc_device_island_no_response_bit},
    },{1u},{0x10104u,0x104u},{0u},
        SourceScDeviceIslandSources{});
    no_errors(connectivity_only);
    check_task_mapping(connectivity_only);
    require(root(connectivity_only,0u)==root(connectivity_only,1u) &&
            count(connectivity_only,0u).responding_nodes==2u &&
            count(connectivity_only,0u).admitted_edges==0u &&
            header(connectivity_only).runnable_components==1u &&
            header(connectivity_only).responding_nodes==2u &&
            header(connectivity_only).admitted_edges==0u,
            "Response-disabled contact lost accurate connectivity without a Dy source");

    auto first=evaluate(7u,edges,{1u,0u,1u,1u,0u,1u});
    no_errors(first);
    require(root(first,0u)==0u && root(first,1u)==0u &&
            root(first,2u)==0u && root(first,3u)==3u &&
            root(first,4u)==4u && root(first,5u)==4u &&
            root(first,6u)==6u,
            "Device Sc merged unrelated accurate islands");
    check_task_mapping(first);
    const auto connected=count(first,0u);
    const auto independent=count(first,4u);
    const auto initial=header(first);
    require(initial.runnable_components==2u &&
            initial.dispatch_x==2u &&
            initial.dispatch_y==1u && initial.dispatch_z==1u &&
            initial.responding_nodes==5u &&
            initial.admitted_edges==4u &&
            task_nodes(first,0u)==3u &&
            task_edges(first,0u)==3u &&
            task(first,0u).position_iterations==6u &&
            task(first,0u).velocity_iterations==2u &&
            task_nodes(first,4u)==2u &&
            task_edges(first,4u)==1u &&
            task(first,0u).descriptor_begin==0u &&
            task(first,4u).descriptor_begin==3u,
            "Device Sc runnable task stream omitted or mixed components");
    require(connected.responding_nodes==3u &&
            connected.admitted_edges==3u &&
            connected.active_seeds==1u &&
            connected.position_iterations==6u &&
            connected.velocity_iterations==2u &&
            independent.responding_nodes==2u &&
            independent.admitted_edges==1u &&
            independent.active_seeds==1u &&
            independent.position_iterations==6u &&
            independent.velocity_iterations==2u &&
            count(first,3u).admitted_edges==1u &&
            count(first,3u).active_seeds==0u &&
            count(first,6u).admitted_edges==1u,
            "Device Sc accurate island admission counts are incorrect");
    check_task_mapping(first);
    for(std::size_t i=0u;i<edges.size();++i) {
        const auto value=admitted(first,i);
        require(value.source_index==edges[i].source_index &&
                value.edge_index==edges[i].edge_index &&
                value.node_a==edges[i].node_a &&
                value.node_b==edges[i].node_b &&
                value.kind==edges[i].kind,
                "Device Sc reordered or changed an authored manager");
    }
    require(admitted(first,0u).island_root==0u &&
            admitted(first,1u).island_root==0u &&
            admitted(first,2u).island_root==invalid &&
            admitted(first,3u).island_root==4u &&
            admitted(first,4u).island_root==3u &&
            admitted(first,5u).island_root==6u &&
            admitted(first,6u).island_root==invalid &&
            admitted(first,7u).island_root==invalid &&
            admitted(first,8u).island_root==0u,
            "Device Sc admitted an inactive touch or discarded a live edge");

    // Removing one edge of a cycle must not split the component while
    // its surviving route remains connected.
    auto surviving_route=evaluate(7u,edges,{0u,0u,1u,1u,0u,1u});
    no_errors(surviving_route);
    require(root(surviving_route,0u)==0u &&
            root(surviving_route,1u)==0u &&
            root(surviving_route,2u)==0u &&
            count(surviving_route,0u).admitted_edges==2u &&
            admitted(surviving_route,0u).island_root==invalid &&
            admitted(surviving_route,8u).island_root==0u,
            "Lost chord split an island with a surviving accurate route");

    // Accurate connectedness is independent of Dy row admission.
    // A zero-impulse contact or a response-disabled constraint remains
    // a graph edge but must not consume a solver descriptor or task slot.
    auto nonresponding=edges;
    nonresponding[0].kind=2u;
    nonresponding[1].kind=3u;
    auto no_response=evaluate(7u,nonresponding,{1u,0u,1u,1u,0u,1u});
    no_errors(no_response);
    require(root(no_response,0u)==0u &&
            root(no_response,1u)==0u &&
            root(no_response,2u)==0u &&
            count(no_response,0u).responding_nodes==3u &&
            count(no_response,0u).admitted_edges==1u &&
            count(no_response,0u).active_seeds==1u &&
            count(no_response,0u).position_iterations==6u &&
            task_edges(no_response,0u)==1u &&
            admitted(no_response,0u).island_root==0u &&
            admitted(no_response,0u).kind==2u &&
            admitted(no_response,1u).island_root==0u &&
            admitted(no_response,1u).kind==3u &&
            admitted(no_response,8u).island_root==0u,
            "Device Sc conflated topology with Dy response admission");

    // A lost bridge and chord split the previously connected island.
    auto split=evaluate(7u,edges,{0u,0u,1u,1u,0u,0u});
    no_errors(split);
    check_task_mapping(split);
    require(root(split,0u)==0u && root(split,1u)==1u &&
            root(split,2u)==1u && root(split,3u)==3u &&
            count(split,0u).admitted_edges==0u &&
            count(split,1u).admitted_edges==1u &&
            count(split,1u).active_seeds==0u &&
            count(split,1u).position_iterations==6u &&
            header(split).runnable_components==2u &&
            admitted(split,0u).island_root==invalid &&
            admitted(split,8u).island_root==invalid,
            "Lost source touches did not split accurate device connectivity");
    // A new touch merges the live joint island with its neighbor.
    auto merged=evaluate(7u,edges,{0u,1u,1u,1u,0u,0u});
    no_errors(merged);
    require(root(merged,1u)==root(merged,2u) &&
            root(merged,2u)==root(merged,3u) &&
            root(merged,0u)!=root(merged,3u) &&
            count(merged,1u).admitted_edges==3u &&
            admitted(merged,2u).island_root==1u,
            "Found contact did not merge exactly its accurate components");

    // A newly touching edge joins the previously independent awake
    // island into one device task. Losing that edge immediately
    // restores two accurate tasks with separate active seeds.
    auto bridge=edges;
    bridge.push_back({6u,2u,4u,19u,0u});
    auto joined=evaluate(7u,bridge,{1u,0u,1u,1u,0u,1u,1u});
    no_errors(joined);
    check_task_mapping(joined);
    require(root(joined,0u)==root(joined,4u) &&
            root(joined,5u)==0u &&
            count(joined,0u).responding_nodes==5u &&
            count(joined,0u).admitted_edges==5u &&
            count(joined,0u).active_seeds==2u &&
            count(joined,0u).position_iterations==6u &&
            count(joined,0u).velocity_iterations==2u &&
            admitted(joined,9u).island_root==0u &&
            header(joined).runnable_components==1u &&
            header(joined).responding_nodes==5u &&
            header(joined).admitted_edges==5u &&
            task_edges(joined,0u)==5u,
            "A new contact failed to propagate active Dy admission");
    auto detached=evaluate(7u,bridge,{1u,0u,1u,1u,0u,1u,0u});
    no_errors(detached);
    require(root(detached,0u)==0u &&
            root(detached,4u)==4u &&
            count(detached,0u).responding_nodes==3u &&
            count(detached,0u).active_seeds==1u &&
            count(detached,4u).responding_nodes==2u &&
            count(detached,4u).active_seeds==1u &&
            admitted(detached,9u).island_root==invalid &&
            header(detached).runnable_components==2u &&
            header(detached).responding_nodes==5u &&
            header(detached).admitted_edges==4u &&
            task_edges(detached,4u)==1u,
            "Lost contact retained a cross-island Dy task dependency");

    // A no-edge frame leaves each responding node as a singleton;
    // no dormant previous-frame component may survive.
    auto empty=evaluate(7u,{}, {0u});
    no_errors(empty);
    for(std::uint32_t i=0u;i<7u;++i)
        require(root(empty,i)==i &&
                count(empty,i).responding_nodes==1u &&
                count(empty,i).admitted_edges==0u,
                "Quiet zero-edge device graph retained an old union");

    // CPU Gu and device PCM publish into the same EdgeIndex touch
    // history. Physical connectivity cannot be asserted by a host bit.
    auto mixed_gu=edges;
    mixed_gu.push_back({70u,3u,4u,22u,0u});
    std::vector<std::uint32_t> gu_touches(71u,0u);
    constexpr std::array<std::uint32_t,6> pcm_touches{1u,0u,1u,1u,0u,1u};
    std::copy(pcm_touches.begin(),pcm_touches.end(),gu_touches.begin());
    gu_touches[70u]=1u;
    auto new_gu_prior=gu_touches;
    new_gu_prior[70u]=0u;
    auto host_connected=evaluate(7u,mixed_gu,gu_touches);
    no_errors(host_connected);
    check_task_mapping(host_connected);
    require(root(host_connected,3u)==root(host_connected,4u) &&
            root(host_connected,3u)!=root(host_connected,0u) &&
            count(host_connected,3u).responding_nodes==3u &&
            count(host_connected,3u).admitted_edges==3u &&
            admitted(host_connected,9u).source_index==22u &&
            admitted(host_connected,9u).island_root==3u,
            "Published CPU Gu touch lost device accurate connectivity");
    // The same published contact is new only when the journaled prior
    // touch is zero. A source-side kind flag cannot manufacture a wake.
    auto cpu_gu_new=mixed_gu;
    const std::vector<std::uint32_t> dormant_gu_flags{
        4u|0x100u,5u|0x200u,6u|0x100u,4u|0x200u,
        5u|0x100u,6u|0x200u,4u|0x100u};
    auto host_found=evaluate(7u,cpu_gu_new,gu_touches,
                             dormant_gu_flags,new_gu_prior);
    no_errors(host_found);
    check_task_mapping(host_found);
    require(root(host_found,3u)==root(host_found,4u) &&
            count(host_found,3u).active_seeds==1u &&
            header(host_found).runnable_components==1u &&
            header(host_found).responding_nodes==3u &&
            header(host_found).admitted_edges==3u,
            "New CPU Gu contact did not wake its accurate device island");
    auto host_persists=evaluate(
        7u,mixed_gu,gu_touches,dormant_gu_flags);
    no_errors(host_persists);
    require(header(host_persists).runnable_components==0u &&
            count(host_persists,3u).active_seeds==0u,
            "Persistent CPU Gu touch repeatedly woke a dormant component");
    auto lost_gu_touches=gu_touches;
    lost_gu_touches[70u]=0u;
    auto disconnected_gu=evaluate(7u,mixed_gu,lost_gu_touches);
    no_errors(disconnected_gu);
    require(root(disconnected_gu,3u)!=root(disconnected_gu,4u) &&
            admitted(disconnected_gu,9u).island_root==invalid,
            "CPU Gu contact bypassed its device physical-touch state");

    auto malformed_host=mixed_gu;
    malformed_host.back().kind=8u;
    auto rejected_host=evaluate(7u,malformed_host,gu_touches);
    require((header(rejected_host).errors&1u)!=0u &&
            header(rejected_host).runnable_components==0u,
            "Source Sc accepted a host physical-touch override");
    auto invalid_host_joint=mixed_gu;
    invalid_host_joint.back().kind=source_sc_device_island_device_joint_bit;
    auto rejected_host_joint=evaluate(
        7u,invalid_host_joint,gu_touches);
    require((header(rejected_host_joint).errors&1u)!=0u &&
            header(rejected_host_joint).runnable_components==0u,
            "Device Sc accepted device-joint metadata on a contact edge");

    auto only_host=evaluate(1u,{
        {0u,0u,invalid,23u,0u},
    },{1u},{4u|0x100u},{0u});
    no_errors(only_host);
    check_task_mapping(only_host);
    require(header(only_host).runnable_components==1u &&
            header(only_host).responding_nodes==1u &&
            header(only_host).admitted_edges==1u,
            "CPU Gu-only scene lost device EdgeIndex history admission");
    auto invalid_handle=evaluate(1u,{
        {invalid,0u,invalid,23u,0u},
    },{1u},{
        4u|0x100u|source_sc_device_island_active_bit});
    require((header(invalid_handle).errors&1u)!=0u &&
            header(invalid_handle).runnable_components==0u &&
            admitted(invalid_handle,0u).island_root==invalid,
            "Invalid Sc EdgeIndex admitted a CPU Gu device task");

    // Joint-only admission works without any contact-history allocation.
    auto joints_only=evaluate(3u,{
        {71u,0u,1u,0u,1u},
        {72u,1u,2u,1u,1u},
    },{});
    no_errors(joints_only);
    require(root(joints_only,0u)==0u &&
            root(joints_only,1u)==0u &&
            root(joints_only,2u)==0u &&
            count(joints_only,0u).admitted_edges==2u &&
            count(joints_only,0u).active_seeds==1u &&
            count(joints_only,0u).position_iterations==6u &&
            count(joints_only,0u).velocity_iterations==2u &&
            header(joints_only).runnable_components==1u &&
            header(joints_only).responding_nodes==3u &&
            task_edges(joints_only,0u)==2u,
            "Joint-only islands require nonexistent PCM touch storage");

    // Dormant components retain their exact connectivity but enqueue
    // no numerical Dy task until an authored or interacting node wakes.
    auto dormant_flags=std::vector<std::uint32_t>{
        4u|0x100u,5u|0x200u,6u|0x100u,4u|0x200u,
        5u|0x100u,6u|0x200u,4u|0x100u};
    auto dormant=evaluate(7u,edges,{1u,0u,1u,1u,0u,1u},
                          dormant_flags);
    no_errors(dormant);
    require(root(dormant,1u)==0u &&
            root(dormant,5u)==4u &&
            count(dormant,0u).responding_nodes==3u &&
            count(dormant,0u).admitted_edges==3u &&
            header(dormant).runnable_components==0u &&
            header(dormant).dispatch_x==0u &&
            header(dormant).dispatch_y==1u &&
            header(dormant).dispatch_z==1u &&
            header(dormant).responding_nodes==0u &&
            header(dormant).admitted_edges==0u,
            "Dormant source islands generated redundant GPU Dy tasks");

    // An authored seed reaches two accurate roots through a real SAP
    // bridge, both before and after that bridge leaves the candidate set.
    const std::vector<SourceScDeviceIslandEdge> seeded_edges{
        {71u,0u,1u,0u,1u},{72u,2u,3u,1u,1u},{73u,4u,5u,2u,1u}};
    constexpr auto sleeping=fyzz::native::gpu_dy_speculative_wake_sleeping;
    for(const auto nodes:{6u,257u}) {
        for(const bool retired:{false,true}) {
            auto candidates=seeded_edges;
            if(!retired)candidates.push_back({0u,1u,2u,0u,2u});
            SourceScDeviceIslandSources seeded_sources{0u,0u,3u,true};
            // Sleep metadata includes unrelated components and nodes.
            std::vector<std::uint32_t> flags(nodes,4u|sleeping);
            flags[0]=4u;
            if(retired) {
                seeded_sources.speculative_bridge_count=1u;
                flags.insert(flags.end(),{1u,2u});
            }
            seeded_sources.speculative_seed_count=1u;
            flags.push_back(0u);
            const auto seeded=evaluate(nodes,candidates,retired?
                std::vector<std::uint32_t>{}:std::vector<std::uint32_t>{0u},
                std::move(flags),{},seeded_sources);
            no_errors(seeded);
            check_task_mapping(seeded);
            require(header(seeded).runnable_components==2u &&
                    header(seeded).responding_nodes==4u &&
                    header(seeded).admitted_edges==2u &&
                    count(seeded,4u).active_seeds==0u &&
                    root(seeded,0u)!=root(seeded,2u),
                "Device speculative union changed accurate connectivity or wake reach");
        }
    }

    for(const auto nodes:{6u,257u}) {
        std::vector<fyzz::BodyId> ids(nodes);
        for(std::uint32_t i=0u;i<nodes;++i)ids[i]=9u+i*3u;
        auto candidates=seeded_edges;
        // Place the retired bridge in a distinct workgroup on the
        // parallel schedule, beyond an entirely dormant live chain.
        if(nodes>128u)
            for(std::uint32_t i=3u;i<128u;++i)
                candidates.push_back({100u+i,i+3u,i+4u,i,1u});
        for(auto& edge:candidates) {
            edge.node_a=ids[edge.node_a];
            edge.node_b=ids[edge.node_b];
        }
        SourceScDeviceIslandSources sources{0u,0u,
            static_cast<std::uint32_t>(candidates.size()),true};
        sources.actor_ids=ids;
        sources.actor_slot_end=ids.back()+1u;
        sources.speculative_bridge_count=1u;
        std::vector<std::uint32_t> flags(nodes,4u|sleeping);
        flags[0]=4u;
        sources.speculative_seed_count=3u;
        flags.insert(flags.end(),{ids[1],ids[2],ids[0],ids[0]+1u,ids.back()+1u});
        const auto next=[&](const DeviceResult* previous,bool retained) {
            return evaluate(nodes,candidates,{},flags,{},sources,
                {},std::nullopt,{},0u,previous,retained);
        };
        const auto initial=next(nullptr,false);
        const auto retained=next(&initial,true);
        for(const auto* result:{&initial,&retained}) {
            no_errors(*result);
            check_task_mapping(*result);
            require(header(*result).runnable_components==2u &&
                    header(*result).responding_nodes==4u &&
                    header(*result).admitted_edges==2u &&
                    count(*result,4u).active_seeds==0u &&
                    root(*result,0u)!=root(*result,2u),
                "Stable retired endpoint changed wake reach or accurate connectivity");
        }
        // An absent BodyId in the inverse projection's address range
        // must not alias a current responding actor.
        flags[nodes+1u]=ids[2]+1u;
        const auto missing=next(&retained,true);
        require((header(missing).errors&16u)!=0u &&
                header(missing).dispatch_x==0u,
                "Absent retired BodyId acquired a speculative wake endpoint");
    }

    // A new physical touch propagates through the SAP component without
    // a host wake-membership mask. Authored wake takes precedence and
    // propagates only to sleeping members; disconnected roots stay dormant.
    const std::vector<SourceScDeviceIslandEdge> conditional_edges{
        {71u,0u,1u,0u,1u},{72u,2u,3u,1u,1u},
        {73u,4u,5u,2u,1u},{74u,6u,7u,3u,1u},
        {0u,1u,2u,0u,2u},{1u,3u,4u,1u,2u},{2u,0u,invalid,2u,2u}};
    for(const auto nodes:{8u,257u}) {
        for(const bool authored:{false,true}) {
            std::vector<std::uint32_t> flags(nodes,4u);
            flags[2u]=flags[3u]=4u|sleeping;
            flags[6u]=flags[7u]=4u|sleeping;
            SourceScDeviceIslandSources sources{0u,0u,4u,true};
            if(authored) {
                sources.speculative_seed_count=1u;
                flags.push_back(0u);
            }
            const auto conditional=evaluate(nodes,conditional_edges,{0u,0u,1u},
                std::move(flags),{0u,0u,0u},sources);
            no_errors(conditional);
            check_task_mapping(conditional);
            require(header(conditional).runnable_components==(authored?2u:3u) &&
                    header(conditional).responding_nodes==(authored?4u:6u) &&
                    header(conditional).admitted_edges==(authored?2u:3u) &&
                    count(conditional,2u).active_seeds!=0u &&
                    (count(conditional,4u).active_seeds!=0u)==!authored &&
                    count(conditional,6u).active_seeds==0u,
                "Device speculative wake lost source-specific reach");
        }
    }

    // A physically new contact wakes an otherwise dormant dynamic
    // component before Sc has consumed its host Gu witness. A persistent
    // touch does not repeatedly wake it; losing that touch does not
    // synthesize an active numerical task.
    const std::vector<SourceScDeviceIslandEdge> wake_edges{
        {0u,0u,1u,20u,0u},
        {1u,1u,2u,21u,0u},
    };
    const std::vector<std::uint32_t> sleeping_flags{
        4u|0x100u,5u|0x200u,6u|0x100u};
    auto found_wake=evaluate(3u,wake_edges,{1u,1u},
                             sleeping_flags,{0u,1u});
    no_errors(found_wake);
    check_task_mapping(found_wake);
    require(root(found_wake,0u)==0u &&
            root(found_wake,2u)==0u &&
            count(found_wake,0u).active_seeds==1u &&
            header(found_wake).runnable_components==1u &&
            header(found_wake).responding_nodes==3u &&
            header(found_wake).admitted_edges==2u &&
            task(found_wake,0u).position_iterations==6u,
            "New physical touch failed to wake GPU accurate component");
    auto continued=evaluate(3u,wake_edges,{1u,1u},
                            sleeping_flags,{1u,1u});
    no_errors(continued);
    check_task_mapping(continued);
    require(root(continued,0u)==0u &&
            header(continued).runnable_components==0u &&
            count(continued,0u).active_seeds==0u,
            "Persistent physical touch repeatedly woke a dormant island");
    auto removed=evaluate(3u,wake_edges,{0u,1u},
                          sleeping_flags,{1u,1u});
    no_errors(removed);
    check_task_mapping(removed);
    require(root(removed,0u)==0u &&
            root(removed,1u)==1u &&
            header(removed).runnable_components==0u &&
            count(removed,1u).active_seeds==0u,
            "Lost physical touch emitted a spurious device wake task");

    // A connected kinematic veto keeps a ready component runnable.
    // A lost contact removes the veto, and a shared kinematic cannot
    // connect independent dynamic components.
    const auto veto=source_sc_device_island_kinematic_awake_bit;
    const std::vector<SourceScDeviceIslandEdge> veto_edges{
        {0u,0u,1u,0u,source_sc_device_island_joint_bit},
        {0u,1u,invalid,0u,veto},
        {1u,2u,invalid,1u,veto},
    };
    auto vetoed=evaluate(3u,veto_edges,{1u,1u},sleeping_flags,{1u,1u});
    no_errors(vetoed);
    check_task_mapping(vetoed);
    require(header(vetoed).runnable_components==2u &&
            header(vetoed).responding_nodes==3u &&
            header(vetoed).admitted_edges==3u &&
            root(vetoed,0u)!=root(vetoed,2u),
            "Kinematic sleep veto merged or suppressed accurate components");
    auto no_veto=evaluate(3u,veto_edges,{0u,0u},sleeping_flags,{1u,1u});
    no_errors(no_veto);
    require(header(no_veto).runnable_components==0u,
            "Lost kinematic contacts retained a numerical sleep veto");

    // Actor-local activity changes without replacing canonical edge projection.
    for(const auto nodes:{3u,257u}) {
        std::vector<fyzz::BodyId> ids(nodes);
        for(std::uint32_t i=0u;i<nodes;++i)ids[i]=i*2u;
        const auto kin=ids.back()+5u;
        const auto fixed=kin+1u;
        SourceScDeviceIslandSources sources{};
        sources.contact_managers=3u;
        sources.edge_revision=1u;
        sources.actor_ids=ids;
        sources.actor_slot_end=ids.back()+1u;
        const std::vector<SourceScDeviceIslandEdge> edges{
            {0u,ids[0],kin,0u,0u},
            {1u,kin,ids[1],1u,0u},
            {2u,ids[2],fixed,2u,0u}};
        const std::vector<std::uint32_t> flags;
        std::vector<std::uint32_t> words(fixed+1u,0u);
        words[fixed]=(1u<<18u)|fyzz::native::gpu_dy_candidate_response_bit;
        for(const auto id:ids)words[id]=4u|(1u<<16u)|(1u<<18u)|
            fyzz::native::gpu_dy_candidate_response_bit|
            fyzz::native::gpu_dy_candidate_sleeping_bit;
        const auto next=[&](const DeviceResult* previous,bool awake) {
            words[kin]=(1u<<18u)|fyzz::native::gpu_dy_candidate_response_bit|
                fyzz::native::gpu_dy_candidate_kinematic_bit|
                (awake?fyzz::native::gpu_dy_candidate_kinematic_awake_bit:0u);
            return evaluate(nodes,edges,{1u,1u,1u},flags,{1u,1u,1u},sources,
                {},std::nullopt,{},0u,previous,previous!=nullptr,words);
        };
        const auto quiet=next(nullptr,false);
        const auto awake=next(&quiet,true);
        const auto settled=next(&awake,false);
        for(const auto* result:{&quiet,&awake,&settled}) {
            no_errors(*result);
            check_task_mapping(*result);
            require(root(*result,0u)!=root(*result,1u) &&
                    admitted(*result,0u).node_b==invalid &&
                    admitted(*result,1u).node_a==invalid &&
                    admitted(*result,2u).node_b==invalid &&
                    root(*result,2u)!=root(*result,0u) &&
                    root(*result,2u)!=root(*result,1u),
                "Canonical immovable identity became a responding node");
        }
        require(header(quiet).runnable_components==0u &&
                header(awake).runnable_components==2u &&
                header(settled).runnable_components==0u &&
                header(awake).connectivity_reused!=0u &&
                header(settled).connectivity_reused!=0u,
            "Resident actor activity did not update retained graph admission");
    }

    // An omitted PCM manager retains physical touch, but a previous
    // producer's new-touch marker must not activate it again. Both
    // admission schedules retain their endpoint projection.
    for(const auto nodes:{3u,257u}) {
        std::vector<fyzz::BodyId> ids(nodes);
        std::iota(ids.begin(),ids.end(),0u);
        SourceScDeviceIslandSources sources{};
        sources.contact_managers=1u;
        sources.pcm_capacity.sources=1u;
        sources.edge_revision=1u;
        sources.actor_ids=ids;
        sources.actor_slot_end=nodes;
        const std::vector<SourceScDeviceIslandEdge> edges{{0u,0u,1u,0u,0u}};
        const std::vector<std::uint32_t> words(nodes,4u|(1u<<16u)|(1u<<18u)|
            fyzz::native::gpu_dy_candidate_response_bit|
            fyzz::native::gpu_dy_candidate_sleeping_bit);
        const auto next=[&](const DeviceResult* previous,std::uint32_t stamp,
                            std::uint32_t epoch) {
            return evaluate(nodes,edges,{0x10101u},{},{stamp},sources,
                {},std::nullopt,{},0u,previous,previous!=nullptr,words,epoch);
        };
        const auto found=next(nullptr,2u<<1u,2u);
        const auto omitted=next(&found,2u<<1u,3u);
        const auto refreshed=next(&omitted,(4u<<1u)|1u,4u);
        const auto found_again=next(&refreshed,5u<<1u,5u);
        for(const auto* result:{&found,&omitted,&refreshed,&found_again})
            no_errors(*result);
        require(header(found).runnable_components==1u &&
                header(omitted).runnable_components==0u &&
                header(refreshed).runnable_components==0u &&
                header(found_again).runnable_components==1u &&
                header(omitted).connectivity_reused!=0u &&
                header(refreshed).connectivity_reused!=0u,
            "Retained contact producer epoch did not preserve new-touch activation");
    }

    // No responding nodes may coexist with live static/kinematic
    // managers. The task header must be zeroed even when last frame's
    // output allocation contains a nonzero runnable task count.
    auto no_dynamic=evaluate(0u,{
        {0u,invalid,invalid,91u,0u},
        {42u,invalid,invalid,92u,1u},
    },{1u});
    no_errors(no_dynamic);
    require(header(no_dynamic).runnable_components==0u &&
            header(no_dynamic).responding_nodes==0u &&
            header(no_dynamic).admitted_edges==0u &&
            header(no_dynamic).dispatch_x==0u &&
            admitted(no_dynamic,0u).source_index==91u &&
            admitted(no_dynamic,0u).island_root==invalid &&
            admitted(no_dynamic,1u).source_index==92u &&
            admitted(no_dynamic,1u).island_root==invalid,
            "Nonresponding-only frame replayed stale Dy task admission");
    auto touch_only=evaluate(0u,{}, {0u});
    no_errors(touch_only);
    require(header(touch_only).runnable_components==0u &&
            header(touch_only).dispatch_x==0u,
            "Contact-history-only frame admitted a spurious numerical task");
    auto empty_scene=evaluate(0u,{}, {});
    no_errors(empty_scene);
    require(header(empty_scene).runnable_components==0u &&
            header(empty_scene).responding_nodes==0u &&
            header(empty_scene).admitted_edges==0u &&
            header(empty_scene).dispatch_x==0u &&
            header(empty_scene).dispatch_y==1u &&
            header(empty_scene).dispatch_z==1u,
            "Empty frame retained a previous device task header");

    // The prefix crosses 128-block boundaries without nondeterministic
    // task scatter or a CPU island count. Almost all nodes are dormant;
    // sparse active roots exercise the first, last and middle blocks.
    // Uniform singleton tasks share a lane-packed indirect launch.
    // One additional edge must restore full workgroup-per-task dispatch.
    constexpr std::uint32_t compact_nodes=256u;
    std::vector<std::uint32_t> compact_flags(
        compact_nodes,4u|source_sc_device_island_active_bit);
    std::vector<SourceScDeviceIslandEdge> compact_edges;
    compact_edges.reserve(compact_nodes);
    for(std::uint32_t node=0u;node<compact_nodes;++node)
        compact_edges.push_back({
            node,node,invalid,node,source_sc_device_island_joint_bit});
    const auto compact=evaluate(compact_nodes,compact_edges,{},compact_flags);
    no_errors(compact);
    check_task_mapping(compact);
    require(header(compact).runnable_components==compact_nodes &&
            header(compact).admitted_edges==compact_nodes &&
            header(compact).dispatch_x==2u &&
            header(compact).packed_only() && header(compact).has_packed_task(),
        "Compact 256-node Sc graph bypassed packed GPU task admission");
    for(std::uint32_t i=0u;i<compact_nodes;++i)
        require(load<std::uint32_t>(compact.second,
                    compact.first.body_order+i*4u)==i &&
                load<std::uint32_t>(compact.second,
                    compact.first.response_tokens+i*4u)==i,
            "Compact 256-node Sc graph changed canonical source order");

    constexpr std::uint32_t packed_nodes=257u;
    std::vector<std::uint32_t> packed_flags(
        packed_nodes,4u|source_sc_device_island_active_bit);
    std::vector<SourceScDeviceIslandEdge> packed_edges;
    packed_edges.reserve(packed_nodes+1u);
    for(std::uint32_t node=0u;node<packed_nodes;++node)
        packed_edges.push_back({
            node,node,invalid,node,source_sc_device_island_joint_bit});
    const auto packed=evaluate(packed_nodes,packed_edges,{},packed_flags);
    no_errors(packed);
    check_task_mapping(packed);
    require(header(packed).runnable_components==packed_nodes &&
            header(packed).packed_only() && header(packed).has_packed_task() &&
            header(packed).dispatch_x==3u,
            "Device Sc failed to pack independent singleton tasks");
    // Parallel numerical remap covers both typed response and body streams.
    std::vector<std::uint32_t> body_rows(packed_nodes),packed_joint_rows(packed_nodes);
    for(std::uint32_t i=0u;i<packed_nodes;++i) {
        body_rows[i]=i+100u;
        packed_joint_rows[i]=packed_nodes-1u-i;
    }
    auto device_joint_edges=packed_edges;
    for(auto& edge:device_joint_edges)
        edge.kind|=source_sc_device_island_device_joint_bit;
    const auto remapped=evaluate(
        packed_nodes,device_joint_edges,{},packed_flags,{},std::nullopt,
        body_rows,512u,packed_joint_rows,packed_nodes);
    no_errors(remapped);
    require(header(remapped).runnable_components==packed_nodes &&
            header(remapped).admitted_edges==packed_nodes,
        "Parallel Sc remap changed independent numerical task admission");
    for(std::uint32_t i=0u;i<packed_nodes;++i)
        require(load<std::uint32_t>(remapped.second,
                    remapped.first.body_order+i*4u)==body_rows[i] &&
                load<std::uint32_t>(remapped.second,
                    remapped.first.response_tokens+i*4u)==
                    (0x80000000u|packed_joint_rows[i]),
            "Parallel Sc remap changed body or joint response identity");
    packed_edges.push_back({
        packed_nodes,0u,invalid,packed_nodes,
        source_sc_device_island_joint_bit});
    const auto mixed=evaluate(packed_nodes,packed_edges,{},packed_flags);
    no_errors(mixed);
    check_task_mapping(mixed);
    require(header(mixed).runnable_components==packed_nodes &&
            header(mixed).has_non_singleton_task() &&
            header(mixed).has_packed_task() &&
            header(mixed).dispatch_x==packed_nodes,
            "Device Sc incorrectly packed a dependent task");

    constexpr std::uint32_t prefix_nodes=32769u;
    std::vector<std::uint32_t> prefix_flags(prefix_nodes,4u|0x100u);
    for(const std::uint32_t root_id:{
            0u,127u,128u,16383u,16384u,32767u,32768u})
        prefix_flags[root_id]|=source_sc_device_island_active_bit;
    const std::vector<SourceScDeviceIslandEdge> prefix_edges{
        {6u,16384u,invalid,42u,source_sc_device_island_joint_bit},
        {4u,128u,invalid,43u,source_sc_device_island_joint_bit},
        {2u,0u,invalid,44u,source_sc_device_island_joint_bit},
        {3u,0u,invalid,45u,source_sc_device_island_joint_bit|
                                source_sc_device_island_no_response_bit},
        {5u,16383u,invalid,46u,source_sc_device_island_joint_bit},
        {7u,32767u,invalid,47u,source_sc_device_island_joint_bit},
        {8u,32768u,invalid,48u,source_sc_device_island_joint_bit},
    };
    auto prefix=evaluate(prefix_nodes,prefix_edges,{},prefix_flags);
    no_errors(prefix);
    check_task_mapping(prefix);
    require(header(prefix).runnable_components==7u &&
            header(prefix).dispatch_x==7u &&
            header(prefix).admitted_edges==6u &&
            count(prefix,0u).task_index==0u &&
            count(prefix,127u).task_index==1u &&
            count(prefix,128u).task_index==2u &&
            count(prefix,16383u).task_index==3u &&
            count(prefix,16384u).task_index==4u &&
            count(prefix,32767u).task_index==5u &&
            count(prefix,32768u).task_index==6u &&
            task(prefix,0u).descriptor_begin==0u &&
            task(prefix,127u).descriptor_begin==1u &&
            task(prefix,128u).descriptor_begin==1u &&
            task(prefix,16383u).descriptor_begin==2u &&
            task(prefix,16384u).descriptor_begin==3u &&
            task(prefix,32767u).descriptor_begin==4u &&
            task(prefix,32768u).descriptor_begin==5u &&
            count(prefix,32768u).task_index==6u,
            "Device Sc prefix reordered roots or cross-block response offsets");

    // Interleaved response streams span multiple radix tiles and root
    // bytes; dormant and no-response edges never enter numerical ordering.
    constexpr std::uint32_t radix_nodes=257u;
    std::vector<std::uint32_t> radix_flags(radix_nodes,4u|0x100u);
    for(const auto id:{0u,127u,256u})
        radix_flags[id]|=source_sc_device_island_active_bit;
    std::vector<SourceScDeviceIslandEdge> radix_edges;
    for(std::uint32_t i=0u;i<517u;++i) {
        const auto owner=i%4u==0u?0u:i%4u==1u?256u:
                         i%4u==2u?127u:1u;
        radix_edges.push_back({i,owner,invalid,517u-i,
            (i%5u==0u?0u:source_sc_device_island_joint_bit)|
            (i%17u==0u?source_sc_device_island_no_response_bit:0u)});
    }
    auto radix=evaluate(radix_nodes,radix_edges,
        std::vector<std::uint32_t>(517u,0x10101u),radix_flags);
    no_errors(radix);
    check_task_mapping(radix);
    require(radix.first.response_scratch-radix.first.response_primary==
                ((radix_nodes*4u+15u)&~15u) &&
            header(radix).runnable_components==3u &&
            header(radix).admitted_edges>300u,
            "Device Sc multi-tile response scatter missed runnable components");

    // Repeated admission must not read stale compact indices when the
    // runnable stream becomes empty, then expands across radix blocks.
    {
        constexpr std::uint32_t nodes=257u;
        constexpr std::uint32_t candidates=1024u;
        std::vector<SourceScDeviceIslandEdge> edges;
        std::vector<std::uint32_t> touches(candidates,0x10101u);
        for(std::uint32_t i=0u;i<candidates;++i)
            edges.push_back({i,i%nodes,invalid,i,
                i%4u==0u?0u:source_sc_device_island_no_response_bit});
        std::vector<std::uint32_t> flags(nodes,4u);
        // Stable physical touch alone does not activate dormant nodes.
        const auto dormant=evaluate(nodes,edges,touches,flags);
        no_errors(dormant);
        check_task_mapping(dormant);
        require(header(dormant).responding_nodes==0u &&
                header(dormant).admitted_edges==0u,
                "Dormant graph produced a numerical sort stream");
        for(auto& word:flags)word|=source_sc_device_island_active_bit;
        const auto active=evaluate(nodes,edges,touches,flags,{},std::nullopt,
                                   {},std::nullopt,{},0u,&dormant);
        no_errors(active);
        check_task_mapping(active);
        require(header(active).responding_nodes==nodes &&
                header(active).admitted_edges==candidates/4u,
                "Expanded numerical sort stream lost runnable identities");
        for(auto& word:flags)word&=~source_sc_device_island_active_bit;
        const auto again=evaluate(nodes,edges,touches,flags,{},std::nullopt,
                                  {},std::nullopt,{},0u,&active);
        no_errors(again);
        check_task_mapping(again);
        require(header(again).responding_nodes==0u &&
                header(again).admitted_edges==0u,
                "Retained graph republished dormant numerical identities");
    }

    // A single radix pass publishes directly without an index stream.
    std::vector<std::uint32_t> short_flags(5u,4u|0x100u);
    short_flags[0u]|=source_sc_device_island_active_bit;
    short_flags[4u]|=source_sc_device_island_active_bit;
    std::vector<SourceScDeviceIslandEdge> short_edges;
    for(std::uint32_t i=0u;i<385u;++i)
        short_edges.push_back({i,i%3u==0u?0u:i%3u==1u?4u:3u,
            invalid,385u-i,source_sc_device_island_joint_bit|
            (i%13u==0u?source_sc_device_island_no_response_bit:0u)});
    auto short_radix=evaluate(5u,short_edges,{},short_flags);
    no_errors(short_radix);
    check_task_mapping(short_radix);
    require(header(short_radix).runnable_components==2u &&
            short_radix.first.response_scratch==0u &&
            short_radix.first.radix_histogram-short_radix.first.response_primary==32u,
            "Device Sc single-pass radix reserves unused index storage");

    // An adversarial source order forces multiple simultaneous root
    // changes. Concurrent CAS unions must resolve one canonical root,
    // even for a deep graph with reversed edge encounter order.
    constexpr std::uint32_t chain_nodes=257u;
    std::vector<SourceScDeviceIslandEdge> chain{};
    chain.reserve(chain_nodes-1u);
    for(std::uint32_t i=chain_nodes-1u;i>0u;--i)
        chain.push_back({
            100u+i,i,i-1u,chain_nodes-1u-i,1u});
    auto long_chain=evaluate(chain_nodes,chain,{0u});
    no_errors(long_chain);
    for(std::uint32_t i=0u;i<chain_nodes;++i)
        require(root(long_chain,i)==0u,
                "Device accurate connectivity left a deep graph disconnected");
    require(header(long_chain).runnable_components==1u &&
            header(long_chain).responding_nodes==chain_nodes &&
            header(long_chain).admitted_edges==chain_nodes-1u &&
            task_edges(long_chain,0u)==chain_nodes-1u &&
            count(long_chain,0u).responding_nodes==chain_nodes &&
            count(long_chain,0u).admitted_edges==chain_nodes-1u &&
            count(long_chain,0u).active_seeds==65u &&
            count(long_chain,0u).position_iterations==6u &&
            count(long_chain,0u).velocity_iterations==2u,
            "Device island admission lost joint constraints under contention");
    for(std::size_t i=0u;i<chain.size();++i)
        require(admitted(long_chain,i).island_root==0u &&
                admitted(long_chain,i).source_index==chain[i].source_index,
                "Device island joint admission lost source ordering");

    // Two moving rigid bodies attached to one kinematic node must not
    // merge through that nonresponding endpoint. The kinematic neither
    // acquires a solver-body ordinal nor shifts the authored body order.
    const std::vector<std::uint32_t> kinematic_flags{
        4u|0x100u|source_sc_device_island_active_bit,
        source_sc_device_island_nonresponding_bit,
        5u|0x200u|source_sc_device_island_active_bit};
    const std::vector<SourceScDeviceIslandEdge> kinematic_joints{
        {0u,0u,1u,0u,source_sc_device_island_joint_bit|
             source_sc_device_island_no_response_bit},
        {1u,2u,1u,0u,source_sc_device_island_joint_bit|
             source_sc_device_island_no_response_bit}};
    const auto independent_dynamic=evaluate(
        3u,kinematic_joints,{},kinematic_flags);
    no_errors(independent_dynamic);
    check_task_mapping(independent_dynamic);
    require(root(independent_dynamic,0u)!=root(independent_dynamic,2u) &&
            count(independent_dynamic,1u).responding_nodes==0u &&
            header(independent_dynamic).runnable_components==2u &&
            header(independent_dynamic).responding_nodes==2u &&
            load<std::uint32_t>(independent_dynamic.second,
                independent_dynamic.first.body_order)==0u &&
            load<std::uint32_t>(independent_dynamic.second,
                independent_dynamic.first.body_order+4u)==2u,
            "Nonresponding kinematic incorrectly united dynamic islands");

    // A touching contact with that endpoint still admits its dynamic
    // response token and body, without integrating the kinematic row.
    const auto dynamic_kinematic_contact=evaluate(
        3u,{{0u,0u,1u,0u,0u}},{1u},kinematic_flags,{0u},
        SourceScDeviceIslandSources{1u,0u,0u});
    no_errors(dynamic_kinematic_contact);
    check_task_mapping(dynamic_kinematic_contact);
    require(header(dynamic_kinematic_contact).runnable_components==2u &&
            header(dynamic_kinematic_contact).responding_nodes==2u &&
            header(dynamic_kinematic_contact).admitted_edges==1u &&
            count(dynamic_kinematic_contact,0u).admitted_edges==1u,
            "Kinematic contact lost its dynamic numerical admission");

    // A source descriptor index needs 30 bits; larger identifiers
    // must invalidate indirect numerical launch, not alias its tag.
    auto oversized_source=edges;
    oversized_source[0].source_index=0x40000000u;
    const auto invalid_token=evaluate(7u,oversized_source,
                                      {1u,0u,1u,1u,0u,1u});
    require((header(invalid_token).errors&64u)!=0u &&
            header(invalid_token).dispatch_x==0u,
            "Device Sc source token overflow could launch the wrong constraint");

    // Malformed generation/edge/node handles must not silently join
    // unrelated solver bodies or access unallocated GPU touch history.
    auto bad_edges=edges;
    bad_edges[0].edge_index=128u;
    bad_edges[1].node_b=1024u;
    bad_edges[2].kind=8u;
    std::vector<std::uint32_t> malformed_flags{
        4u|0x10000u|0x100u,5u|0x200u,6u|0x100u,
        4u|0x200u,0u,6u|0x200u,4u|0x100u};
    const auto rejected=evaluate(7u,bad_edges,{1u,0u,1u,1u,0u,1u},
                                 malformed_flags);
    const auto error=load<std::uint32_t>(rejected.second,0u);
    require((error&19u)==19u &&
            header(rejected).runnable_components==0u &&
            header(rejected).dispatch_x==0u &&
            admitted(rejected,0u).island_root==invalid &&
            admitted(rejected,1u).island_root==invalid &&
            admitted(rejected,2u).island_root==invalid,
            "Device Sc accepted invalid touch or responding endpoint");
}
} // namespace

int main(int argc,char** argv) {
    try {
        require(argc==5,"Expected Sc publication, compact, topology and radix shaders");
#ifdef FYZZXYZZY_TEST_D3D12
        Context context(Backend::D3D12);
#else
        Context context(Backend::Vulkan);
#endif
        verify(context,argv[1],argv[2],argv[3],argv[4]);
        std::cout<<"Source Sc device accurate island admission PASS\n";
        return 0;
    } catch(const std::exception& error) {
        std::cerr<<"Source Sc device accurate island admission FAILED: "
                 <<error.what()<<'\n';
        return 1;
    }
}
