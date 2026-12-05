// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0
// PxgCudaBroadPhaseSap::runRadixSort / RS_CALCULATERANKS_MULTIBLOCK_COUNT.
// Wave-optimized stable 4-bit LSD radix, source 32x3x256 work distribution. Original
// key/payload ping-pong pointers; histograms stay in the source allocation.
#ifdef __spirv__
[[vk::binding(0,0)]]
#endif
RWByteAddressBuffer inKeyX:register(u0,space0);
#ifdef __spirv__
[[vk::binding(1,0)]]
#endif
RWByteAddressBuffer inRankX:register(u1,space0);
#ifdef __spirv__
[[vk::binding(2,0)]]
#endif
RWByteAddressBuffer outKeyX:register(u2,space0);
#ifdef __spirv__
[[vk::binding(3,0)]]
#endif
RWByteAddressBuffer outRankX:register(u3,space0);
#ifdef __spirv__
[[vk::binding(4,0)]]
#endif
RWByteAddressBuffer countX:register(u4,space0);
#ifdef __spirv__
[[vk::binding(5,0)]]
#endif
RWByteAddressBuffer inKeyY:register(u5,space0);
#ifdef __spirv__
[[vk::binding(6,0)]]
#endif
RWByteAddressBuffer inRankY:register(u6,space0);
#ifdef __spirv__
[[vk::binding(7,0)]]
#endif
RWByteAddressBuffer outKeyY:register(u7,space0);
#ifdef __spirv__
[[vk::binding(8,0)]]
#endif
RWByteAddressBuffer outRankY:register(u8,space0);
#ifdef __spirv__
[[vk::binding(9,0)]]
#endif
RWByteAddressBuffer countY:register(u9,space0);
#ifdef __spirv__
[[vk::binding(10,0)]]
#endif
RWByteAddressBuffer inKeyZ:register(u10,space0);
#ifdef __spirv__
[[vk::binding(11,0)]]
#endif
RWByteAddressBuffer inRankZ:register(u11,space0);
#ifdef __spirv__
[[vk::binding(12,0)]]
#endif
RWByteAddressBuffer outKeyZ:register(u12,space0);
#ifdef __spirv__
[[vk::binding(13,0)]]
#endif
RWByteAddressBuffer outRankZ:register(u13,space0);
#ifdef __spirv__
[[vk::binding(14,0)]]
#endif
RWByteAddressBuffer countZ:register(u14,space0);
struct Params {
    uint ikx;
    uint irx;
    uint okx;
    uint orx;
    uint cx;
    uint iky;
    uint iry;
    uint oky;
    uint ory;
    uint cy;
    uint ikz;
    uint irz;
    uint okz;
    uint orz;
    uint cz;
    uint numKeys;
    uint startBit;
    uint pad0;
    uint pad1;
    uint pad2;
};
#ifdef __spirv__
[[vk::push_constant]] Params p;
#else
ConstantBuffer<Params> p:register(b0,space0);
#endif

uint load_key(uint axis,uint byteOffset) {if(axis==0u)return inKeyX.Load(byteOffset);if(axis==1u)return inKeyY.Load(byteOffset);return inKeyZ.Load(byteOffset);}
uint load_rank(uint axis,uint byteOffset) {if(axis==0u)return inRankX.Load(byteOffset);if(axis==1u)return inRankY.Load(byteOffset);return inRankZ.Load(byteOffset);}
uint2 load_count_pair(uint axis,uint byteOffset) {if(axis==0u)return countX.Load2(byteOffset);if(axis==1u)return countY.Load2(byteOffset);return countZ.Load2(byteOffset);}
void store_key(uint axis,uint byteOffset,uint value) {if(axis==0u)outKeyX.Store(byteOffset,value);else if(axis==1u)outKeyY.Store(byteOffset,value);else outKeyZ.Store(byteOffset,value);}
void store_rank(uint axis,uint byteOffset,uint value) {if(axis==0u)outRankX.Store(byteOffset,value);else if(axis==1u)outRankY.Store(byteOffset,value);else outRankZ.Store(byteOffset,value);}
groupshared uint bucketBase[16];
groupshared uint chunkBase[16];
groupshared uint claimedWaves;
// Eight independent packed digit pairs, with up to 64 waves per group.
groupshared uint wavePrefixes[8u * 64u];

[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID) {
    const uint block = group.x;
    const uint axis = group.y;
    const uint inputKeys=axis==0u?p.ikx:(axis==1u?p.iky:p.ikz);
    const uint inputRanks=axis==0u?p.irx:(axis==1u?p.iry:p.irz);
    const uint outputKeys=axis==0u?p.okx:(axis==1u?p.oky:p.okz);
    const uint outputRanks=axis==0u?p.orx:(axis==1u?p.ory:p.orz);
    const uint radixCounts=axis==0u?p.cx:(axis==1u?p.cy:p.cz);

    const uint numVectors = (p.numKeys + 3u) / 4u;
    const uint requiredBlocks = (numVectors + 255u) / 256u;
    const uint iterationsPerBlock = (requiredBlocks + 31u) / 32u;
    if (iterationsPerBlock * block * 256u >= numVectors) return;

    if (thread.x == 0u) claimedWaves = 0u;
    GroupMemoryBarrierWithGroupSync();

    const uint laneCount = WaveGetLaneCount();
    const uint laneIndex = WaveGetLaneIndex();
    uint waveId = 0u;
    if (WaveIsFirstLane()) InterlockedAdd(claimedWaves, 1u, waveId);
    waveId = WaveReadLaneFirst(waveId);
    const uint waveCount = 256u / laneCount;
    const uint logicalThread = waveId * laneCount + laneIndex;

    // Scan the digit-major histogram once per group. Each digit's
    // selected lane supplies the prefix immediately before this partition.
    const uint2 counts = load_count_pair(axis,radixCounts + logicalThread * 8u);
    const uint pairTotal = counts.x + counts.y;
    const uint pairPrefix = WavePrefixSum(pairTotal);
    const uint histogramWaveTotal = WaveActiveSum(pairTotal);
    if (WaveIsFirstLane()) wavePrefixes[waveId] = histogramWaveTotal;
    const uint partitionPair = block >> 1u;
    if ((logicalThread & 15u) == partitionPair)
        bucketBase[logicalThread >> 4u] = pairPrefix +
            ((block & 1u) != 0u ? counts.x : 0u);
    GroupMemoryBarrierWithGroupSync();

    if (thread.x < 16u) {
        const uint selectedWave = (thread.x * 16u + partitionPair) / laneCount;
        uint base = bucketBase[thread.x];
        for (uint wave = 0u; wave < selectedWave; ++wave)
            base += wavePrefixes[wave];
        bucketBase[thread.x] = base;
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint iter = 0u; iter < iterationsPerBlock; ++iter) {
        const uint vectorIndex =
            iterationsPerBlock * block * 256u + iter * 256u + logicalThread;
        const bool hasVector = vectorIndex < numVectors;
        uint4 keys = uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
        uint4 ranks = uint4(0u, 0u, 0u, 0u);
        if (hasVector) {
            [unroll]
            for (uint lane = 0u; lane < 4u; ++lane) {
                const uint scalar = vectorIndex * 4u + lane;
                if (scalar < p.numKeys) {
                    keys[lane] = load_key(axis,inputKeys + scalar * 4u);
                    ranks[lane] = load_rank(axis,inputRanks + scalar * 4u);
                }
            }
        }
        const uint4 digits = (keys >> p.startBit) & 15u;

        uint4 localRanks = uint4(0u, 0u, 0u, 0u);
        [loop]
        for (uint pair = 0u; pair < 8u; ++pair) {
            const uint firstDigit = pair * 2u;
            uint firstCount = 0u, secondCount = 0u;
            if (hasVector) {
                [unroll]
                for (uint lane = 0u; lane < 4u; ++lane) {
                    firstCount += digits[lane] == firstDigit ? 1u : 0u;
                    secondCount += digits[lane] == firstDigit + 1u ? 1u : 0u;
                }
            }
            const uint packed = firstCount | (secondCount << 16u);
            const uint wavePrefix = WavePrefixSum(packed);
            const uint waveTotal = WaveActiveSum(packed);
            if (WaveIsFirstLane()) wavePrefixes[pair * 64u + waveId] = waveTotal;

            uint precedingFirst = wavePrefix & 0xffffu;
            uint precedingSecond = wavePrefix >> 16u;
            if (hasVector) {
                [unroll]
                for (uint lane = 0u; lane < 4u; ++lane) {
                    if (digits[lane] == firstDigit)
                        localRanks[lane] = precedingFirst++;
                    else if (digits[lane] == firstDigit + 1u)
                        localRanks[lane] = precedingSecond++;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // Each digit pair has one owner for the inter-wave prefix and
        // advances its two buckets by the exact number of keys in this chunk.
        if (thread.x < 8u) {
            const uint firstDigit = thread.x * 2u;
            const uint offset = thread.x * 64u;
            uint total = 0u;
            for (uint wave = 0u; wave < waveCount; ++wave) {
                const uint count = wavePrefixes[offset + wave];
                wavePrefixes[offset + wave] = total;
                total += count;
            }
            chunkBase[firstDigit] = bucketBase[firstDigit];
            chunkBase[firstDigit + 1u] = bucketBase[firstDigit + 1u];
            bucketBase[firstDigit] += total & 0xffffu;
            bucketBase[firstDigit + 1u] += total >> 16u;
        }
        GroupMemoryBarrierWithGroupSync();

        if (hasVector) {
            [unroll]
            for (uint lane = 0u; lane < 4u; ++lane) {
                const uint scalar = vectorIndex * 4u + lane;
                if (scalar < p.numKeys) {
                    const uint digit = digits[lane];
                    const uint prefix = wavePrefixes[(digit >> 1u) * 64u + waveId];
                    const uint preceding = (digit & 1u) == 0u ?
                        (prefix & 0xffffu) : (prefix >> 16u);
                    const uint destination = chunkBase[digit] + preceding + localRanks[lane];
                    store_key(axis,outputKeys + destination * 4u, keys[lane]);
                    store_rank(axis,outputRanks + destination * 4u, ranks[lane]);
                }
            }
        }
        // No wave may reuse the prefix table before the chunk's scatter.
        GroupMemoryBarrierWithGroupSync();
    }
}
