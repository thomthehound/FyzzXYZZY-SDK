// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0

#include "dense_contact_workload.h"
#include <iostream>
#include <string_view>
#if FYZZXYZZY_ENABLE_PHYSX_SOURCE
#include <PxPhysicsAPI.h>
#endif

int main(int argc,char** argv) {
    try {
        if(argc<2 || argc>3)throw std::invalid_argument(
            "Expected native or reference, followed by an optional hardware_dense scenario");
        const std::string_view mode=argv[1];
        const std::string_view scenario=argc==3?argv[2]:"hardware_dense_smoke";
        fyzz::WorldOptions options{};
        if(mode=="native")options.execution=fyzz::ExecutionMode::NativeCpu;
        else if(mode=="reference")options.execution=fyzz::ExecutionMode::ReferencePhysXCpu;
        else throw std::invalid_argument("Unknown CPU executor");
#if FYZZXYZZY_ENABLE_PHYSX_SOURCE
        if(mode=="reference")
            std::cout<<"FYZZXYZZY_METRIC suite=dense_reference"
                     <<" sdk_version="<<PX_PHYSICS_VERSION
                     <<" cpu_workers=2 broadphase=pabp solver=pgs\n";
#endif
        fyzz::World world(options);
        fyzz::test::dense::run(world,scenario,mode=="native"?"native_cpu":"reference_cpu");
        std::cout<<"Dense CPU contact "<<mode<<' '<<scenario<<" PASS\n";
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<"Dense CPU contact workload: "<<e.what()<<'\n';
        return 1;
    }
}
