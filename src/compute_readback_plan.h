// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "fyzzxyzzy/compute.h"

#include <algorithm>
#include <limits>
#include <numeric>

namespace fyzz::compute {

struct ReadbackCopy {
    BufferId source;
    std::size_t source_offset,bytes;
};

struct ReadbackOutput {
    void* data;
    std::size_t offset,bytes;
};

struct ReadbackPlan {
    std::vector<ReadbackCopy> copies;
    std::vector<ReadbackOutput> outputs;
    std::size_t bytes=0u;
};

// Coalesce overlapping, adjacent and explicitly authorized source ranges.
// Publication retains caller order and the exact requested extents.
inline ReadbackPlan plan_readback(std::span<const DownloadSpan> downloads) {
    const auto less=[](const DownloadSpan& a,const DownloadSpan& b) {
        return a.source<b.source ||
            (a.source==b.source && a.source_offset<b.source_offset);
    };
    std::vector<std::size_t> order;
    if(!std::is_sorted(downloads.begin(),downloads.end(),less)) {
        order.resize(downloads.size());
        std::iota(order.begin(),order.end(),std::size_t{0});
        std::sort(order.begin(),order.end(),[&](auto a,auto b) {
            return less(downloads[a],downloads[b]);
        });
    }
    ReadbackPlan plan;
    const auto extend=[&](std::size_t bytes) {
        if(bytes>std::numeric_limits<std::size_t>::max()-plan.bytes)
            throw std::overflow_error("GPU readback staging size overflow");
        plan.bytes+=bytes;
    };
    plan.copies.reserve(downloads.size());
    plan.outputs.resize(downloads.size());
    for(std::size_t i=0u;i<downloads.size();++i) {
        const auto index=order.empty()?i:order[i];
        const auto& item=downloads[index];
        std::size_t offset=plan.bytes;
        if(!plan.copies.empty()) {
            auto& last=plan.copies.back();
            if(last.source==item.source &&
               (item.source_offset-last.source_offset<=last.bytes ||
                item.source_offset-last.source_offset-last.bytes<=item.source_merge_prefix)) {
                const auto relative=item.source_offset-last.source_offset;
                offset=plan.bytes-last.bytes+relative;
                const auto extent=relative+item.bytes;
                if(extent>last.bytes) {
                    extend(extent-last.bytes);
                    last.bytes=extent;
                }
                plan.outputs[index]={item.data,offset,item.bytes};
                continue;
            }
        }
        plan.copies.push_back({item.source,item.source_offset,item.bytes});
        extend(item.bytes);
        plan.outputs[index]={item.data,offset,item.bytes};
    }
    return plan;
}

} // namespace fyzz::compute
