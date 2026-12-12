/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file flash_attn_block_cube_dn_unmerged_arch92_new.h
 * \brief FANoQuantGqaBlockCubeDnUnmergedNew —— arch92 不合轴 DN 新模板（templateId=3, config 6-9）
 *        的 Cube block（AIC 侧）。
 *
 * 设计口径：
 *   - task = 一个 Q block（mBaseSize=128 行，内部按 s1=0/1 拆成两个 64 行半区）x 一个 S2 base block
 *     （D64 为 384，D72/D128/D192 为 256），不是一个 Q block 的全部 KV；
 *   - 循环：MM1 为 for s1 -> for s2segment(2) -> for d（D192 的 d=2，其余 d=1）；
 *           MM2 为 for s1 -> for s2segment(2)（MM2 的 M=DV 为单块，无 d 循环）；
 *   - s2 分两段只为 L0C/fixpipe 服务，两段 fixpipe 写同一个 score 槽，槽内按 s2 行连续摆放
 *     （行距 = HALF_M = 64），Vec1 每个 s1 对 (actS2, 64) 只调用一次 VF，向量侧不再按 s2 分块；
 *   - MM1：K -> Qᵀ，M=s2 段、N=本 s1 有效行数、K=d；K L1 每个 task 拷满 S2base*D 一次，
 *     Q L1/L0B 每个 s1 拷满 D；fixpipe 的 dualDstCtl=0，Mmad 的 unitFlag 在最后一个 d 置 last；
 *   - MM2：Vᵀ x Pᵀ，M=DV、N=本 s1 有效行数、K=s2 段；V L1 每个 task 拷满 S2base*DV 一次，
 *     P L1 每个 s1 用一个满槽（64*S2base）；L0C 跨两个 s2 段累加，fixpipe 每个 s1 一次写
 *     O_BLOCK[s1]（DN 累加布局 [d][64]，行距 HALF_M）。
 *
 * UB 槽（AIC 生产 / AIV 消费，槽号与跨核 flag id 同号；与 Vec block 的 UbLayout 前两段同序同尺寸）：
 *   score 0/1 : s1=0/1 各一个 64*S2base FP32 槽；每个 s1 一次 ready/free（id 0/1）。
 *               C1 在本 s1 写之前 wait free，两个 s2 段都 fixpipe 完再 set ready。
 *   O     2/3 : s1=0/1 各一个 64 x align16(DV) FP32 槽（模板 DV 恒 16 对齐；DN 累加布局 [d][64]，
 *               行距 HALF_M；D72 档按模板 DV=128 分配，fixpipe 按 align16(72)=80 行写出）；每个 s1 一次
 *               ready/free（id 2/3）。fixpipe 前 wait free，fixpipe 后 set ready。
 *   P L1  4..9: 6 槽，slot=(loop*2+s1)%6；每个 s1 一次 ready/free（id 4+slot）。
 *               MM2 在 s2 段循环前 wait ready，两个段的 P L0B 都装完再 set free。
 * AIV 侧 InitCrossCoreSync 发放 score(0/1)、O(2/3) 的初始 free token；P(4..9) 由 AIC 发放。
 * 每个 (task, s1) 严格一次 score/O/P 的 ready+free 交换，与 s1 半区是否为空无关，flag 计数与数据无关。
 *
 * L1（与 Vec block 一致：P 从 0 起；Cube 再排 Q、KV）：
 *   P  6 槽 x 64*S2base*2B；Q 2 槽 x 64*D*2B（槽号=s1）；KV 共享池 4 槽（D192 为 2 槽）x S2base*D*2B。
 *   预算（编译期断言）：D64 496KB、D72/D128 480KB、D192 432KB（P6+Q2+KV4/2 恰好压满）。
 *   K/V 共用同一组槽、同一轮转 id：MM1 拷 K 后推进一次，MM2 拷 V 后再推进一次（PRELOAD_N=1 下
 *   同一 task 的 K/V 不保证同槽）。
 */
#ifndef FLASH_ATTN_BLOCK_CUBE_DN_UNMERGED_ARCH92_NEW_H_
#define FLASH_ATTN_BLOCK_CUBE_DN_UNMERGED_ARCH92_NEW_H_

#include "../utils/flash_attn_type.h"
#include "../../../common/op_kernel/matmul.h"
#include "../../../common/op_kernel/const_def.h"
#include "../../../common/op_kernel/arch_info.h"
#include "../utils/attn_softmax_dn_bn1s1s2_vf.h"

using namespace fa_base_matmul;

namespace FlashAttnKernel {
using ArchInfo::CV_RATIO;

// BMM1 的一个 S2 处理段 = 一次 MMAD（可多 d chunk）+ 一条 fixpipe 搬出。
//   s2Start  -> A(K) 行起点（LoadData mStartPosition）
//   mmadRows -> MMAD 的 m（同时是 A 装载行数）
//   fixRows  -> fixpipe 的 mSize；ndNum=2 时兼作 srcNdStride
//   scoreCol -> fixpipe 写 score 的物理列
//   ndNum    -> 2 = 单 MMAD 按行分两段写出（dstNdStride 在 ndNum=1 时不生效，调用点统一传）
struct DnBmm1Part {
    uint32_t s2Start;
    uint32_t mmadRows;
    uint32_t fixRows;
    uint32_t scoreCol;
    uint16_t ndNum;
};

// 把 actS2 切成 1~2 个 BMM1 段（所有 S2 分割/尾块形态判断的单一来源）：
//   - actS2 > segRows：两段（满 tile / 近满 tile / 大尾块统一），切点 = 16*ceil(actS2/32)；
//   - 其余：单 MMAD，S2 轴补到 2*split（32 对齐），一条 ndNum=2 fixpipe 写两段。
// 段数只由"每段行上限 segRows"（L0C 单块 m<=128）决定；两段时第二段物理列固定 half+GAP。
// 切点公式与 VF 的 part0 / vec 的 r0 一致（arch35/arch92 cube 各一份）。
__aicore__ inline uint32_t BuildDnBmm1Parts(uint32_t actS2, uint32_t s2BaseSize, uint32_t segRows, uint32_t gapCols,
                                            DnBmm1Part* parts)
{
    const uint32_t secondPhys = s2BaseSize / 2U + gapCols;
    const uint32_t split = ((actS2 + 31U) >> 5) << 4; // 16 对齐，>= 16
    if (actS2 > segRows) {                            // 两段
        parts[0] = {0U, split, split, 0U, 1U};
        parts[1] = {split, actS2 - split, actS2 - split, secondPhys, 1U};
        return 2U;
    }
    // 单 MMAD：S2 轴补到 2*split（32 对齐），一条 ndNum=2 fixpipe 写两段
    parts[0] = {0U, 2U * split, split, 0U, 2U};
    return 1U;
}

template <typename FA_T>
class FANoQuantGqaBlockCubeDnUnmergedNew {
public:
    using INPUT_T = typename FA_T::inputType;
    using OUTPUT_T = typename FA_T::outputType;
    static constexpr uint32_t mBaseSize = (uint32_t)FA_T::mBaseSize;
    static constexpr uint32_t s2BaseSize = (uint32_t)FA_T::s2BaseSize;
    static constexpr uint32_t dBaseSize = (uint32_t)FA_T::dBaseSize;
    static constexpr uint32_t dVBaseSize = (uint32_t)FA_T::dVBaseSize;
    static constexpr FA_LAYOUT LAYOUT_T = FA_T::qLayout;
    static constexpr FA_LAYOUT LAYOUT_KV = FA_T::kvLayout;
    static constexpr FA_LAYOUT LAYOUT_OUT = FA_T::attnOutLayout;
    static constexpr bool PAGE_ATTENTION = FA_T::pageAttention;

    static constexpr FixpipeConfig FIXPIPE_ROW_MAJOR_UB = {CO2Layout::ROW_MAJOR, true};

    using Q_T = INPUT_T;
    using KV_T = INPUT_T;
    using MM_T = float;

    // 单 AIV(CV 1:1) 串行处理两个 64 行半区；N=64 指 MM1/MM2 每个 s1 的 N 轴基本块。
    static constexpr uint32_t HALF_M = mBaseSize / 2U;
    static constexpr uint32_t S1_HALVES = 2U;
    static constexpr uint32_t N_ONE_S1 = HALF_M;
    // MM1 的 s2 分段数（192x2 / 128x2）与 MM2 的 s2 分段数一致；s2 只在 Cube 内部切分。
    static constexpr uint32_t S2_SEGMENTS = 2U;
    static constexpr uint32_t S2_SEG_ROWS = s2BaseSize / S2_SEGMENTS;
    // MM1 的 d 分段：D192 拆 96x2（128x96x2B=24KB，避免 48KB 超过 32KB 单 L0A 槽），其余 1 段。
    static constexpr uint32_t MM1_D_CHUNKS = (dBaseSize == 192U) ? 2U : 1U;
    static constexpr uint32_t MM1_D_CHUNK_K = 96U;
    static constexpr uint32_t MM1_MAX_CHUNK_K = (MM1_D_CHUNKS == 2U) ? MM1_D_CHUNK_K : dBaseSize;
    // 一个 32B 的 K 方向分形含多少个元素（fp16/bf16 为 16）。
    static constexpr uint32_t KV_FRACTAL_ELEM = 32U / sizeof(KV_T);

    static_assert(CV_RATIO == 1U, "arch92 DN unmerged new template requires CV_RATIO=1");
    static_assert(mBaseSize == 128U, "arch92 DN unmerged new template requires mBaseSize=128");
    static_assert(HALF_M == 64U, "arch92 DN unmerged new template s1 half must be 64 rows");
    static_assert(N_ONE_S1 == 64U, "arch92 DN unmerged new template MM N per s1 must be 64");
    static_assert(S2_SEGMENTS == 2U, "arch92 DN unmerged new template splits S2 into 2 segments");
    static_assert((s2BaseSize == 384U && S2_SEG_ROWS == 192U) || (s2BaseSize == 256U && S2_SEG_ROWS == 128U),
                  "arch92 DN unmerged new template expects S2 base 384 (D64) or 256");
    static_assert(dBaseSize == 64U || dBaseSize == 128U || dBaseSize == 192U,
                  "arch92 DN unmerged new template supports template D 64/128/192");
    static_assert(dVBaseSize <= dBaseSize, "arch92 DN unmerged new template requires DV <= D");
    static_assert(dVBaseSize % 16U == 0U, "arch92 DN unmerged new template requires 16-aligned template DV");

    using ConstInfoX = ConstInfo_t;
    const ConstInfoX& constInfo_;

    using SEQLEN_T = uint32_t;
    SeqLensTool<LAYOUT_T, SEQLEN_T>& qSeqLensTool_;
    SeqLensTool<LAYOUT_KV, SEQLEN_T>& kvSeqLensTool_;

    static constexpr GmFormat Q_FORMAT = GetQueryGmFormat<LAYOUT_T>();
    static constexpr GmFormat KV_FORMAT = GetKVGmFormat<LAYOUT_KV, PAGE_ATTENTION>();
    using FaGmTensorQ = FaGmTensor<Q_T, Q_FORMAT, SEQLEN_T, IS_TND<LAYOUT_T>()>;
    using FaGmTensorKV = FaGmTensor<KV_T, KV_FORMAT, SEQLEN_T, IS_TND<LAYOUT_KV>()>;
    FaGmTensorQ queryGm_;
    FaGmTensorKV keyGm_;
    FaGmTensorKV valueGm_;
    CopyQueryGmToL1<Q_T, Q_FORMAT, L1Format::NZ, InnerMLayout::S1_ONLY_LAYOUT> copyQueryGmToL1_;
    CopyKvGmToL1<KV_T, KV_FORMAT> copyKvGmToL1_;
    GlobalTensor<int32_t> blockTableGm_;

    // 核间同步ID（mode 4，单 AIV，无 AIV0_AIV1 offset）
    static constexpr uint64_t CROSS_CORE_SYNC_MODE = 4U;
    static constexpr uint32_t CROSSCORE_MM_0 = 0U;      // score ready/free，按 s1：0/1
    static constexpr uint32_t CROSSCORE_MM2_RES_0 = 2U; // O_BLOCK ready/free，按 s1：2/3
    static constexpr uint32_t CROSSCORE_L1P_0 = 4U;     // P L1 ready/free，按槽：4..9

    // 核内同步ID
    static constexpr uint32_t Q_L1_BUFFER_ID0 = 0U;
    static constexpr uint32_t Q_L1_BUFFER_ID1 = 1U;
    static constexpr uint32_t KV_L1_BUFFER_ID0 = 2U;
    static constexpr uint32_t KV_L1_BUFFER_ID1 = 3U;
    static constexpr uint32_t KV_L1_BUFFER_ID2 = 4U;
    static constexpr uint32_t KV_L1_BUFFER_ID3 = 5U;
    static constexpr uint32_t L0A_BUFFER_ID0 = 6U;
    static constexpr uint32_t L0A_BUFFER_ID1 = 7U;
    static constexpr uint32_t L0B_BUFFER_ID0 = 8U;
    static constexpr uint32_t L0B_BUFFER_ID1 = 9U;
    static constexpr uint32_t L0C_BUFFER_ID0 = 10U;
    static constexpr uint32_t L0C_BUFFER_ID1 = 11U;
    static constexpr uint32_t L0C_BUFFER_ID2 = 12U;
    static constexpr uint32_t L0C_BUFFER_ID3 = 13U;

    // UB：score/O_BLOCK 各 2 槽（按 s1），布局与 Vec block 的 UbLayout 前两段一致。
    static constexpr uint32_t UB_MM1_RES_BUFCNT = 2U;
    static constexpr uint32_t UB_MM1_RES_BUF_BYTES = HALF_M * (s2BaseSize + 2U * DN_SCORE_GAP_COLS) * sizeof(MM_T);
    static constexpr uint32_t UB_MM2_RES_BUFCNT = 2U;
    static constexpr uint32_t UB_MM2_RES_BUF_BYTES = HALF_M * dVBaseSize * sizeof(MM_T);
    static_assert(UB_MM1_RES_BUFCNT == S1_HALVES, "score slot per s1");
    static_assert(UB_MM2_RES_BUFCNT == S1_HALVES, "O_BLOCK slot per s1");
    LocalTensor<uint8_t> ubMm1ResBuffers_;
    LocalTensor<uint8_t> ubMm2ResBuffers_;

    // L1：P 6 槽 + Q 2 槽 + K/V 共享池（D192 2 槽，其余 4 槽）
    static constexpr uint32_t L1_P_BUFCNT = 6U;
    static constexpr uint32_t L1_P_BUF_BYTES = HALF_M * s2BaseSize * sizeof(INPUT_T);
    static constexpr uint32_t L1_Q_BUFCNT = 2U;
    static constexpr uint32_t L1_Q_BUF_BYTES = HALF_M * dBaseSize * sizeof(Q_T);
    static constexpr uint32_t L1_KV_BUFCNT = (dBaseSize > 128U) ? 2U : 4U;
    static constexpr uint32_t L1_KV_BUF_BYTES = s2BaseSize * dBaseSize * sizeof(KV_T);
    static constexpr uint32_t L1_TOTAL_BYTES =
        L1_P_BUFCNT * L1_P_BUF_BYTES + L1_Q_BUFCNT * L1_Q_BUF_BYTES + L1_KV_BUFCNT * L1_KV_BUF_BYTES;
    static constexpr uint32_t L1_BUDGET_BYTES =
        (dBaseSize == 64U) ? (496U * 1024U) : ((dBaseSize == 192U) ? (432U * 1024U) : (480U * 1024U));
    static_assert(L1_TOTAL_BYTES <= L1_BUDGET_BYTES, "arch92 DN unmerged new L1 buffers exceed budget");
    // buffer位置+用途+Buffers, 例如l1PBuffers; 使用时命名: 用途+buffer位置+Tensor, 例如pL1Tensor
    LocalTensor<uint8_t> l1PBuffers_;
    LocalTensor<uint8_t> l1QBuffers_;
    LocalTensor<uint8_t> l1KvBuffers_;
    uint32_t kvL1BufId_ = 0U;

    // L0A/L0B：K/V 的 s2 段、Q/P 各占一槽，32KB 双缓冲
    static constexpr uint32_t L0A_BUFCNT = 2U;
    static constexpr uint32_t L0A_BUF_BYTES = BUFFER_SIZE_BYTE_32K;
    static constexpr uint32_t L0B_BUFCNT = 2U;
    static constexpr uint32_t L0B_BUF_BYTES = BUFFER_SIZE_BYTE_32K;
    static_assert(S2_SEG_ROWS * MM1_MAX_CHUNK_K * sizeof(INPUT_T) <= L0A_BUF_BYTES,
                  "MM1 K segment exceeds one L0A slot");
    static_assert(S2_SEG_ROWS * dVBaseSize * sizeof(INPUT_T) <= L0A_BUF_BYTES, "MM2 V segment exceeds one L0A slot");
    static_assert(dBaseSize * HALF_M * sizeof(Q_T) <= L0B_BUF_BYTES, "MM1 full-D Q exceeds one L0B slot");
    static_assert(S2_SEG_ROWS * HALF_M * sizeof(INPUT_T) <= L0B_BUF_BYTES, "MM2 P segment exceeds one L0B slot");
    LocalTensor<uint8_t> l0ABuffers_;
    LocalTensor<uint8_t> l0BBuffers_;
    uint32_t l0aBufId_ = 0U;
    uint32_t l0bBufId_ = 0U;

    // L0C：4 x 64KB 共享槽（MM1 每个 s2 段一槽，MM2 每个 s1 一槽）
    static constexpr uint32_t L0C_BUFCNT = 4U;
    static constexpr uint32_t L0C_BUF_BYTES = 64U * 1024U;
    static_assert(S2_SEG_ROWS * N_ONE_S1 * sizeof(MM_T) <= L0C_BUF_BYTES, "MM1 score segment exceeds one L0C slot");
    static_assert(dVBaseSize * N_ONE_S1 * sizeof(MM_T) <= L0C_BUF_BYTES, "MM2 O segment exceeds one L0C slot");
    LocalTensor<uint8_t> l0CBuffers_;
    uint32_t l0cBufId_ = 0U;

    __aicore__ inline FANoQuantGqaBlockCubeDnUnmergedNew(ConstInfoX& constInfo,
                                                         SeqLensTool<LAYOUT_T, SEQLEN_T>& qSeqLensTool,
                                                         SeqLensTool<LAYOUT_KV, SEQLEN_T>& kvSeqLensTool)
        : constInfo_(constInfo),
          qSeqLensTool_(qSeqLensTool),
          kvSeqLensTool_(kvSeqLensTool){};

    __aicore__ inline void InitBlock(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value,
                                     __gm__ uint8_t* blockTable)
    {
        if constexpr (PAGE_ATTENTION) {
            blockTableGm_.SetGlobalBuffer((__gm__ int32_t*)blockTable);
        }

        InitQBuffer(constInfo_.bSize, constInfo_.n2Size, constInfo_.gSize, constInfo_.s1Size, constInfo_.dSize,
                    queryGm_, query);
        InitKVBuffer(constInfo_.bSize, constInfo_.s2Size, constInfo_.n2Size, constInfo_.blockSize, constInfo_.dSize,
                     keyGm_, key, constInfo_.keyBnStride, constInfo_.keyN2Stride);
        InitKVBuffer(constInfo_.bSize, constInfo_.s2Size, constInfo_.n2Size, constInfo_.blockSize, constInfo_.dSizeV,
                     valueGm_, value, constInfo_.valueBnStride, constInfo_.valueN2Stride);
    }

    __aicore__ inline void InitBuffers()
    {
        /*--------------------------------------------UB--------------------------------------------*/
        // 前两段必须与 Vec block 的 UbLayout 同序同尺寸：score 从 0 起，O_BLOCK 紧随其后。
        struct UbLayout {
            uint8_t scoreBuffers[UB_MM1_RES_BUFCNT][UB_MM1_RES_BUF_BYTES];  // CV通信：MM1 score
            uint8_t oBlockBuffers[UB_MM2_RES_BUFCNT][UB_MM2_RES_BUF_BYTES]; // CV通信：MM2 O_BLOCK
        };
        static_assert(sizeof(UbLayout) <= 376U * 1024U, "UB buffer too large");
        ubMm1ResBuffers_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, scoreBuffers),
                                                SIZE_OF_MEMBER(UbLayout, scoreBuffers));
        ubMm2ResBuffers_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, oBlockBuffers),
                                                SIZE_OF_MEMBER(UbLayout, oBlockBuffers));

        /*--------------------------------------------L1--------------------------------------------*/
        // P 从 L1 地址 0 起，与 Vec block 的 l1PBuffers_ 完全同址；Cube 再排 Q、KV。
        struct L1Layout {
            uint8_t pBuffers[L1_P_BUFCNT][L1_P_BUF_BYTES];
            uint8_t qBuffers[L1_Q_BUFCNT][L1_Q_BUF_BYTES];
            uint8_t kvBuffers[L1_KV_BUFCNT][L1_KV_BUF_BYTES];
        };
        static_assert(sizeof(L1Layout) <= L1_BUDGET_BYTES, "L1 buffer too large");
        l1PBuffers_ = LocalTensor<uint8_t>(TPosition::A1, OFFSET_OF_MEMBER(L1Layout, pBuffers),
                                           SIZE_OF_MEMBER(L1Layout, pBuffers));
        l1QBuffers_ = LocalTensor<uint8_t>(TPosition::A1, OFFSET_OF_MEMBER(L1Layout, qBuffers),
                                           SIZE_OF_MEMBER(L1Layout, qBuffers));
        l1KvBuffers_ = LocalTensor<uint8_t>(TPosition::A1, OFFSET_OF_MEMBER(L1Layout, kvBuffers),
                                            SIZE_OF_MEMBER(L1Layout, kvBuffers));

        /*--------------------------------------------L0A--------------------------------------------*/
        l0ABuffers_ = LocalTensor<uint8_t>(TPosition::A2, 0U, L0A_BUFCNT * L0A_BUF_BYTES);

        /*--------------------------------------------L0B--------------------------------------------*/
        l0BBuffers_ = LocalTensor<uint8_t>(TPosition::B2, 0U, L0B_BUFCNT * L0B_BUF_BYTES);

        /*--------------------------------------------L0C--------------------------------------------*/
        l0CBuffers_ = LocalTensor<uint8_t>(TPosition::CO1, 0U, L0C_BUFCNT * L0C_BUF_BYTES);
    }

    __aicore__ inline void InitQBuffer(uint32_t batchSize, uint32_t n2Size, uint32_t gSize, uint32_t qSeqSize,
                                       uint32_t headDim, FaGmTensorQ& qGmTensor, __gm__ uint8_t* gm)
    {
        qGmTensor.gmTensor.SetGlobalBuffer((__gm__ Q_T*)gm);
        if constexpr (GmLayoutParams<Q_FORMAT>::CATEGORY == FormatCategory::GM_Q_OUT_BNGSD) {
            qGmTensor.offsetCalculator.Init(batchSize, n2Size, gSize, qSeqSize, headDim, qSeqLensTool_.seqUsedParser);
        } else {
            qGmTensor.offsetCalculator.Init(n2Size, gSize, headDim, qSeqLensTool_.cuSeqLensParser);
        }
    }

    __aicore__ inline void InitKVBuffer(uint32_t batchSize, uint32_t kvSeqSize, uint32_t n2Size,
                                        uint32_t kvCacheBlockSize, uint32_t headDim, FaGmTensorKV& kvGmTensor,
                                        __gm__ uint8_t* gm, uint64_t bnStride = 0, uint64_t n2Stride = 0)
    {
        kvGmTensor.gmTensor.SetGlobalBuffer((__gm__ KV_T*)gm);

        if constexpr (GmLayoutParams<KV_FORMAT>::CATEGORY == FormatCategory::GM_KV_PA_BNBD) {
            kvGmTensor.offsetCalculator.Init(n2Size, kvCacheBlockSize, headDim, blockTableGm_,
                                             constInfo_.maxBlockNumPerBatch, bnStride, n2Stride);
        } else if constexpr (GmLayoutParams<KV_FORMAT>::CATEGORY == FormatCategory::GM_KV_PA_NZ) {
            uint32_t d0 = 32 / sizeof(KV_T);
            uint32_t d1 = headDim / d0;
            kvGmTensor.offsetCalculator.Init(n2Size, kvCacheBlockSize, d1, d0, blockTableGm_,
                                             constInfo_.maxBlockNumPerBatch, bnStride, n2Stride);
        } else if constexpr (GmLayoutParams<KV_FORMAT>::CATEGORY == FormatCategory::GM_KV_BNSD) {
            kvGmTensor.offsetCalculator.Init(batchSize, n2Size, kvSeqSize, headDim, kvSeqLensTool_.seqUsedParser);
        } else if constexpr (GmLayoutParams<KV_FORMAT>::CATEGORY == FormatCategory::GM_KV_TND) {
            kvGmTensor.offsetCalculator.Init(n2Size, headDim, kvSeqLensTool_.cuSeqLensParser);
        }
    }

    // score/O 的 free token 由 AIV（消费者）发放；P L1 的消费者是 AIC，
    // 因此 P free 的启动许可必须由 AIC 在本函数发放。
    __aicore__ inline void InitCrossCoreSync()
    {
        for (uint32_t pBufId = 0U; pBufId < L1_P_BUFCNT; ++pBufId) {
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(CROSSCORE_L1P_0 + pBufId);
        }
    }

    __aicore__ inline void UnInitCrossCoreSync()
    {
        // 排空 score/O 的 free token（每个 s1 一个），使 flag 计数回到 0。
        for (uint32_t s1 = 0U; s1 < S1_HALVES; ++s1) {
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CROSSCORE_MM_0 + s1);
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CROSSCORE_MM2_RES_0 + s1);
        }
    }

    __aicore__ inline void AllocEventID() {}

    __aicore__ inline void FreeEventID() {}

    // 本 s1 半区的有效行数（<= HALF_M），与 Vec block 的 GetS1Rows 同口径。
    static __aicore__ inline uint32_t GetS1Rows(const RunInfo& runInfo, uint32_t s1)
    {
        const uint32_t rowBegin = s1 * HALF_M;
        if (runInfo.actMSize <= rowBegin) {
            return 0U;
        }
        const uint32_t rows = runInfo.actMSize - rowBegin;
        return rows > HALF_M ? HALF_M : rows;
    }

    // 第 seg 个 s2 段在本 task 内的行数（段起点固定为 seg*S2_SEG_ROWS，尾块可能为空段）。
    static __aicore__ inline uint32_t GetS2SegmentRows(uint32_t actS2Size, uint32_t seg)
    {
        const uint32_t segStart = seg * S2_SEG_ROWS;
        if (actS2Size <= segStart) {
            return 0U;
        }
        const uint32_t rows = actS2Size - segStart;
        return rows > S2_SEG_ROWS ? S2_SEG_ROWS : rows;
    }

    // 最后一个非空 s2 段，决定 Mmad 的 unitFlag 何时置 last。
    static __aicore__ inline uint32_t GetLastS2Segment(uint32_t actS2Size)
    {
        return (GetS2SegmentRows(actS2Size, S2_SEGMENTS - 1U) != 0U) ? (S2_SEGMENTS - 1U) : 0U;
    }

    // 与 Vec block 的 GetPL1BufId 同口径：P L1 槽号 = (loop*2+s1)%6。
    static __aicore__ inline uint32_t GetPL1BufId(const RunInfo& runInfo, uint32_t s1)
    {
        return (runInfo.loop * S1_HALVES + s1) % L1_P_BUFCNT;
    }

    __aicore__ inline void CopyQueryHalf(const LocalTensor<Q_T>& dstTensor, uint32_t dOffset, uint32_t dRealSize,
                                         uint32_t s1, RunInfo& runInfo)
    {
        const uint32_t s1Rows = GetS1Rows(runInfo, s1);
        // 计算侧固定按 64 行处理，Q L1 也按 64 行布局；尾块只限制实际拷入的行数。
        FaL1Tensor<Q_T, L1Format::NZ> l1Tensor{.tensor = dstTensor, .rowCount = HALF_M};

        // 不合轴: 任务为单 query 头(n1)的 Q block; s1 半区在 block 内偏移 s1*HALF_M 行
        GmCoordS1Only gmCoord{.bIdx = runInfo.bIdx,
                              .n2Idx = runInfo.n2Idx,
                              .gIdx = runInfo.gIdx,
                              .s1Idx = runInfo.s1Idx + s1 * HALF_M,
                              .dIdx = dOffset,
                              .s1DealSize = s1Rows,
                              .dDealSize = dRealSize};
        copyQueryGmToL1_(l1Tensor, queryGm_, gmCoord);
    }

    __aicore__ inline void CopyKeySlice(const LocalTensor<KV_T>& dstTensor, uint32_t dOffset, uint32_t dRealSize,
                                        RunInfo& runInfo)
    {
        uint32_t dstStride = (runInfo.actSingleLoopS2Size + 15U) >> 4 << 4;
        FaL1Tensor<KV_T, L1Format::NZ> l1Tensor{.tensor = dstTensor, .rowCount = dstStride};

        GmKvCoord gmCoord{.bIdx = runInfo.bIdx,
                          .n2Idx = runInfo.n2Idx,
                          .s2Idx = runInfo.s2Idx,
                          .dIdx = dOffset,
                          .s2DealSize = runInfo.actSingleLoopS2Size,
                          .dDealSize = dRealSize};
        copyKvGmToL1_(l1Tensor, keyGm_, gmCoord);
    }

    __aicore__ inline void CopyValueSlice(const LocalTensor<KV_T>& dstTensor, uint32_t dOffset, uint32_t dRealSize,
                                          RunInfo& runInfo)
    {
        FaL1Tensor<KV_T, L1Format::NZ> l1Tensor{.tensor = dstTensor,
                                                .rowCount = AttentionCommon::Align(runInfo.actSingleLoopS2Size, 16U)};

        GmKvCoord gmCoord{.bIdx = runInfo.bIdx,
                          .n2Idx = runInfo.n2Idx,
                          .s2Idx = runInfo.s2Idx,
                          .dIdx = dOffset,
                          .s2DealSize = runInfo.actSingleLoopS2Size,
                          .dDealSize = dRealSize};
        copyKvGmToL1_(l1Tensor, valueGm_, gmCoord);
    }

    // MM1 的 B = Q，一次装完整 D（D192 为 64x192x2B=24KB，L0B 32KB 放得下）。
    __aicore__ inline void LoadQToL0B(const LocalTensor<Q_T>& qL0BTensor, const LocalTensor<Q_T>& qL1Tensor,
                                      uint32_t s1Rows)
    {
        LoadData2DParamsV2 loadDataParamsB;
        loadDataParamsB.mStartPosition = 0;
        loadDataParamsB.kStartPosition = 0;
        loadDataParamsB.ifTranspose = false;
        loadDataParamsB.mStep = (s1Rows + 15U) >> 4;
        loadDataParamsB.kStep = GetBlockNum<Q_T>((uint32_t)constInfo_.dSize);
        loadDataParamsB.srcStride = loadDataParamsB.mStep;
        loadDataParamsB.dstStride = loadDataParamsB.mStep;
        LoadData(qL0BTensor, qL1Tensor, loadDataParamsB);
    }
    __aicore__ inline void LoadQChunkToL0B(const LocalTensor<Q_T>& qL0BTensor, const LocalTensor<Q_T>& qL1Tensor,
                                           uint32_t s1Rows, uint32_t dIdx, uint32_t chunkD, uint32_t loadK)
    {
        LoadData2DParamsV2 loadDataParamsB;
        loadDataParamsB.mStartPosition = 0;
        loadDataParamsB.kStartPosition = dIdx * (chunkD >> 4);
        loadDataParamsB.ifTranspose = false;
        (void)s1Rows;
        loadDataParamsB.mStep = HALF_M / 16U;
        loadDataParamsB.kStep = loadK >> 4;
        loadDataParamsB.srcStride = loadDataParamsB.mStep;
        loadDataParamsB.dstStride = loadDataParamsB.mStep;
        LoadData(qL0BTensor, qL1Tensor, loadDataParamsB);
    }

    // MM1 的 A = K 的 (s2 段, d 段)：源为 [D/16][S2Align/16] 的 NZ，mStart 选 s2 段、kStart 选 d 段。
    __aicore__ inline void LoadKeyChunkToL0A(const LocalTensor<KV_T>& l0ATensor, const LocalTensor<KV_T>& kL1Tensor,
                                             uint32_t segStart, uint32_t segRows, uint32_t dIdx, const RunInfo& runInfo)
    {
        LoadData2DParamsV2 loadDataParamsA;
        loadDataParamsA.mStartPosition = segStart >> 4;
        loadDataParamsA.ifTranspose = false;
        loadDataParamsA.mStep = (segRows + 15U) >> 4;
        if constexpr (MM1_D_CHUNKS == 2U) {
            loadDataParamsA.kStartPosition = dIdx * (MM1_D_CHUNK_K / KV_FRACTAL_ELEM);
            loadDataParamsA.kStep = MM1_D_CHUNK_K / KV_FRACTAL_ELEM;
        } else {
            loadDataParamsA.kStartPosition = 0U;
            loadDataParamsA.kStep = GetBlockNum<KV_T>((uint32_t)constInfo_.dSize);
        }
        loadDataParamsA.srcStride = (runInfo.actSingleLoopS2Size + 15U) >> 4;
        loadDataParamsA.dstStride = loadDataParamsA.mStep;
        LoadData(l0ATensor, kL1Tensor, loadDataParamsA);
    }

    __aicore__ inline void FixpipeMm1Score(const LocalTensor<MM_T>& dstTensor, const LocalTensor<MM_T>& l0C,
                                           uint32_t segRows, uint32_t srcRows, uint16_t ndNum, uint16_t srcNdStride,
                                           uint32_t dstNdStride, uint32_t s1Rows)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;
        (void)s1Rows;
        fixpipeParams.nSize = HALF_M; // 固定算满 64 行，尾块只影响 Vec 输出
        fixpipeParams.mSize = segRows;
        fixpipeParams.srcStride = (srcRows + 15U) >> 4 << 4;
        fixpipeParams.dstStride = N_ONE_S1; // score 槽行距 = 64，两个 s2 段在槽内按行连续
        fixpipeParams.dualDstCtl = 0;
        fixpipeParams.unitFlag = UNITFLAG_EN_OUTER_LAST; // 读后置 0，允许后续 Mmad 写
        fixpipeParams.params.ndNum = ndNum;
        fixpipeParams.params.srcNdStride = srcNdStride;
        fixpipeParams.params.dstNdStride = dstNdStride;
        Fixpipe<MM_T, MM_T, FIXPIPE_ROW_MAJOR_UB>(dstTensor, l0C, fixpipeParams);
    }

    __aicore__ inline void FixpipeMm2OBlock(const LocalTensor<MM_T>& dstTensor, const LocalTensor<MM_T>& l0C,
                                            uint32_t s1Rows)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;
        (void)s1Rows;
        fixpipeParams.nSize = HALF_M; // 固定算满 64 行，尾块只影响 Vec 输出
        fixpipeParams.mSize = ((uint32_t)constInfo_.dSizeV + 15U) >> 4 << 4; // M = align16(DV)，D72 为 80
        fixpipeParams.srcStride = fixpipeParams.mSize;
        fixpipeParams.dstStride = N_ONE_S1; // DN 累加布局 [d][64]，行距 64
        fixpipeParams.dualDstCtl = 0;
        fixpipeParams.unitFlag = UNITFLAG_EN_OUTER_LAST;
        fixpipeParams.params.ndNum = 1;
        fixpipeParams.params.srcNdStride = 0;
        fixpipeParams.params.dstNdStride = 0;
        Fixpipe<MM_T, MM_T, FIXPIPE_ROW_MAJOR_UB>(dstTensor, l0C, fixpipeParams);
    }

    // ===================== MM1: K x Qᵀ (M=s2 段, N=s1 行, K=d) =====================
    __aicore__ inline void IterateBmm1(RunInfo& runInfo)
    {
        LocalTensor<KV_T> kL1Tensor = l1KvBuffers_[kvL1BufId_ * L1_KV_BUF_BYTES].template ReinterpretCast<KV_T>();
        Mutex::Lock<PIPE_MTE2>(KV_L1_BUFFER_ID0 + kvL1BufId_);
        CopyKeySlice(kL1Tensor, 0, constInfo_.dSize, runInfo); // 每个 task 拷满 S2base*D 一次
        Mutex::Unlock<PIPE_MTE2>(KV_L1_BUFFER_ID0 + kvL1BufId_);
        Mutex::Lock<PIPE_MTE1>(KV_L1_BUFFER_ID0 + kvL1BufId_); // K L1 覆盖 s1=0/1 的全部 L0A 读取

        for (uint32_t s1 = 0U; s1 < S1_HALVES; ++s1) {
            IterateBmm1PerS1(kL1Tensor, s1, runInfo);
        }

        Mutex::Unlock<PIPE_MTE1>(KV_L1_BUFFER_ID0 + kvL1BufId_);
        kvL1BufId_ = (kvL1BufId_ + 1U) % L1_KV_BUFCNT;
    }

    __aicore__ inline void IterateBmm1PerS1(const LocalTensor<KV_T>& kL1Tensor, uint32_t s1, RunInfo& runInfo)
    {
        const uint32_t s1Rows = GetS1Rows(runInfo, s1);
        const uint32_t scoreFlagId = CROSSCORE_MM_0 + s1;
        LocalTensor<MM_T> scoreUb = ubMm1ResBuffers_[s1 * UB_MM1_RES_BUF_BYTES].template ReinterpretCast<MM_T>();

        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(scoreFlagId);

        if (likely(s1Rows != 0U)) {
            const uint32_t actS2 = (uint32_t)runInfo.actSingleLoopS2Size;
            // S2 分段（含尾块形态）由 BuildDnBmm1Parts 统一给出：每段 = 一次 MMAD + 一条 fixpipe。
            DnBmm1Part parts[2];
            const uint32_t partCount = BuildDnBmm1Parts(actS2, s2BaseSize, S2_SEG_ROWS, DN_SCORE_GAP_COLS, parts);
            // ndNum=2 时第二段的 score 列间隔（ndNum=1 时该参数不生效，统一传）
            const uint32_t ndDstStride = (s2BaseSize / 2U + DN_SCORE_GAP_COLS) * N_ONE_S1;
            const uint32_t qL1BufId = s1;
            LocalTensor<Q_T> qL1Tensor = l1QBuffers_[qL1BufId * L1_Q_BUF_BYTES].template ReinterpretCast<Q_T>();

            if (runInfo.isFirstS2Loop) {
                Mutex::Lock<PIPE_MTE2>(Q_L1_BUFFER_ID0 + qL1BufId);
                CopyQueryHalf(qL1Tensor, 0, constInfo_.dSize, s1, runInfo);
                Mutex::Unlock<PIPE_MTE2>(Q_L1_BUFFER_ID0 + qL1BufId);
                Mutex::Lock<PIPE_MTE1>(Q_L1_BUFFER_ID0 + qL1BufId);
            }

            // 方案顺序：for s1 -> for part -> for d
            for (uint32_t part = 0U; part < partCount; ++part) {
                const DnBmm1Part& seg = parts[part];
                const uint32_t l0cBufId = l0cBufId_;
                LocalTensor<MM_T> l0CSubTensor = l0CBuffers_[l0cBufId * L0C_BUF_BYTES].template ReinterpretCast<MM_T>();

                for (uint32_t d = 0U; d < MM1_D_CHUNKS; ++d) {
                    const uint32_t chunkD = (MM1_D_CHUNKS == 1U) ? (uint32_t)constInfo_.dSize : MM1_D_CHUNK_K;
                    const uint32_t loadK = (chunkD + 15U) >> 4 << 4;
                    LocalTensor<Q_T> qL0BTensor =
                        l0BBuffers_[l0bBufId_ * L0B_BUF_BYTES].template ReinterpretCast<Q_T>();
                    LocalTensor<KV_T> l0ATensor =
                        l0ABuffers_[l0aBufId_ * L0A_BUF_BYTES].template ReinterpretCast<KV_T>();

                    // Q L0B 每次 MMAD 前只装当前 d 段；d 之间轮转 L0B 槽
                    Mutex::Lock<PIPE_MTE1>(L0B_BUFFER_ID0 + l0bBufId_);
                    LoadQChunkToL0B(qL0BTensor, qL1Tensor, s1Rows, d, chunkD, loadK);
                    LoadKeyChunkToL0A(l0ATensor, kL1Tensor, seg.s2Start, seg.mmadRows, d, runInfo);
                    Mutex::Unlock<PIPE_MTE1>(L0B_BUFFER_ID0 + l0bBufId_);

                    MmadParams mmadParams;
                    mmadParams.m = seg.mmadRows;
                    mmadParams.n = HALF_M;
                    mmadParams.k = chunkD;
                    mmadParams.cmatrixInitVal = (d == 0U);
                    mmadParams.cmatrixSource = false;
                    mmadParams.unitFlag = (d + 1U == MM1_D_CHUNKS) ? UNITFLAG_EN_OUTER_LAST : UNITFLAG_ENABLE;
                    mmadParams.disableGemv = true;

                    Mutex::Lock<PIPE_M>(L0B_BUFFER_ID0 + l0bBufId_);
                    Mmad(l0CSubTensor, l0ATensor, qL0BTensor, mmadParams);
                    Mutex::Unlock<PIPE_M>(L0B_BUFFER_ID0 + l0bBufId_);
                    l0aBufId_ = (l0aBufId_ + 1U) % L0A_BUFCNT;
                    l0bBufId_ = (l0bBufId_ + 1U) % L0B_BUFCNT;
                }

                FixpipeMm1Score(scoreUb[seg.scoreCol * N_ONE_S1], l0CSubTensor, seg.fixRows, seg.mmadRows, seg.ndNum,
                                static_cast<uint16_t>(seg.fixRows), ndDstStride, s1Rows);
                l0cBufId_ = (l0cBufId_ + 1U) % L0C_BUFCNT;
            }

            if (runInfo.isLastS2Loop) {
                Mutex::Unlock<PIPE_MTE1>(Q_L1_BUFFER_ID0 + qL1BufId);
            }
        }

        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(scoreFlagId);
    }

    // ===================== MM2: Vᵀ x Pᵀ (M=DV, N=s1 行, K=s2 段) =====================
    __aicore__ inline void IterateBmm2(RunInfo& runInfo)
    {
        LocalTensor<KV_T> vL1Tensor = l1KvBuffers_[kvL1BufId_ * L1_KV_BUF_BYTES].template ReinterpretCast<KV_T>();
        Mutex::Lock<PIPE_MTE2>(KV_L1_BUFFER_ID0 + kvL1BufId_);
        CopyValueSlice(vL1Tensor, 0, constInfo_.dSizeV, runInfo); // 每个 task 拷满 S2base*DV 一次
        Mutex::Unlock<PIPE_MTE2>(KV_L1_BUFFER_ID0 + kvL1BufId_);
        Mutex::Lock<PIPE_MTE1>(KV_L1_BUFFER_ID0 + kvL1BufId_); // V L1 覆盖 s1=0/1 的全部 L0A 读取

        for (uint32_t s1 = 0U; s1 < S1_HALVES; ++s1) {
            IterateBmm2PerS1(vL1Tensor, s1, runInfo);
        }

        Mutex::Unlock<PIPE_MTE1>(KV_L1_BUFFER_ID0 + kvL1BufId_);
        kvL1BufId_ = (kvL1BufId_ + 1U) % L1_KV_BUFCNT;
    }

    __aicore__ inline void IterateBmm2PerS1(const LocalTensor<KV_T>& vL1Tensor, uint32_t s1, RunInfo& runInfo)
    {
        const uint32_t s1Rows = GetS1Rows(runInfo, s1);
        const uint32_t actS2 = (uint32_t)runInfo.actSingleLoopS2Size;
        const uint32_t pL1BufId = GetPL1BufId(runInfo, s1);
        const uint32_t pFlagId = CROSSCORE_L1P_0 + pL1BufId;
        const uint32_t oFlagId = CROSSCORE_MM2_RES_0 + s1;
        LocalTensor<Q_T> pL1Tensor = l1PBuffers_[pL1BufId * L1_P_BUF_BYTES].template ReinterpretCast<Q_T>();
        LocalTensor<MM_T> oBlockUb = ubMm2ResBuffers_[s1 * UB_MM2_RES_BUF_BYTES].template ReinterpretCast<MM_T>();

        // 每个 s1 只等一次 P L1 就绪（Vec1 在本 s1 的全部 s2 段搬完后置一次）
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(pFlagId);

        if (likely(s1Rows != 0U)) {
            const uint32_t lastSeg = GetLastS2Segment(actS2);
            LocalTensor<MM_T> l0CSubTensor = l0CBuffers_[l0cBufId_ * L0C_BUF_BYTES].template ReinterpretCast<MM_T>();
            // A = Vᵀ：源 V L1 为 [s2][DV]，转置装载；B = Pᵀ：源 P L1 为 [mFrac][kFrac]，转置装载。

            for (uint32_t seg = 0U; seg < S2_SEGMENTS; ++seg) {
                const uint32_t segRows = GetS2SegmentRows(actS2, seg);
                if (segRows == 0U) {
                    continue;
                }
                LocalTensor<KV_T> l0ATensor = l0ABuffers_[l0aBufId_ * L0A_BUF_BYTES].template ReinterpretCast<KV_T>();
                LocalTensor<Q_T> l0BTensor = l0BBuffers_[l0bBufId_ * L0B_BUF_BYTES].template ReinterpretCast<Q_T>();

                Mutex::Lock<PIPE_MTE1>(L0B_BUFFER_ID0 + l0bBufId_);
                // V L1 是 [S2][DV] 的转置源；显式 2D 装载，srcStride 必须按 S2，而不是 singleN。
                LoadData2DParamsV2 loadV;
                loadV.mStartPosition = (seg * S2_SEG_ROWS) >> 4;
                loadV.kStartPosition = 0;
                loadV.ifTranspose = true;
                loadV.mStep = (segRows + 15U) >> 4;
                loadV.kStep = (constInfo_.dSizeV + 15U) >> 4;
                loadV.srcStride = (actS2 + 15U) >> 4;
                loadV.dstStride = (static_cast<uint32_t>(constInfo_.dSizeV) + 15U) >> 4;
                LoadData(l0ATensor, vL1Tensor, loadV);

                // P L1 是 [mFrac][kFrac]；显式 2D 装载，srcStride 必须按 S2，而不是 singleN。
                LoadData2DParamsV2 loadP;
                loadP.mStartPosition = (seg * S2_SEG_ROWS) >> 4;
                loadP.kStartPosition = 0;
                loadP.ifTranspose = true;
                loadP.mStep = (segRows + 15U) >> 4;
                loadP.kStep = HALF_M / 16U;
                loadP.srcStride = s2BaseSize / 16U; // P L1 行距恒为 s2Base（与尾块无关），V 仍按 actS2
                loadP.dstStride = HALF_M / 16U;
                LoadData(l0BTensor, pL1Tensor, loadP);
                Mutex::Unlock<PIPE_MTE1>(L0B_BUFFER_ID0 + l0bBufId_);

                MmadParams mmadParams;
                mmadParams.m = static_cast<uint32_t>(constInfo_.dSizeV); // DV（D72 的真实 72）
                mmadParams.n = HALF_M;
                mmadParams.k = segRows;
                mmadParams.cmatrixInitVal = (seg == 0U); // L0C 跨 s2 段累加
                mmadParams.cmatrixSource = false;
                // s2 是 K 轴：最后一个非空段置 unitFlag=last
                mmadParams.unitFlag = (seg == lastSeg) ? UNITFLAG_EN_OUTER_LAST : UNITFLAG_ENABLE;
                mmadParams.disableGemv = true;

                Mutex::Lock<PIPE_M>(L0B_BUFFER_ID0 + l0bBufId_);
                Mmad(l0CSubTensor, l0ATensor, l0BTensor, mmadParams);
                Mutex::Unlock<PIPE_M>(L0B_BUFFER_ID0 + l0bBufId_);
                l0aBufId_ = (l0aBufId_ + 1U) % L0A_BUFCNT;
                l0bBufId_ = (l0bBufId_ + 1U) % L0B_BUFCNT;
            }

            // 两个段的 P L0B 都装完：P L1 槽可还给 Vec1
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(pFlagId);

            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(oFlagId);
            FixpipeMm2OBlock(oBlockUb, l0CSubTensor, s1Rows);
            l0cBufId_ = (l0cBufId_ + 1U) % L0C_BUFCNT;
        } else {
            // 空半区：仍然归还 P token，保证每个 (task, s1) 一次 ready/free
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(pFlagId);
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(oFlagId);
        }

        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(oFlagId);
    }
}; // FANoQuantGqaBlockCubeDnUnmergedNew

// AIC/AIV 分编译占位（Mix kernel 在 AIV 侧重编译时使用）
template <typename FA_T>
class FANoQuantGqaBlockCubeDummyDnUnmergedNew {
public:
    static constexpr FA_LAYOUT LAYOUT_T = FA_T::qLayout;
    static constexpr FA_LAYOUT LAYOUT_KV = FA_T::kvLayout;
    using SEQLEN_T = uint32_t;
    using ConstInfoX = ConstInfo_t;

    __aicore__ inline FANoQuantGqaBlockCubeDummyDnUnmergedNew(ConstInfoX& constInfo,
                                                              SeqLensTool<LAYOUT_T, SEQLEN_T>& qSeqLensTool,
                                                              SeqLensTool<LAYOUT_KV, SEQLEN_T>& kvSeqLensTool){};
};

} // namespace FlashAttnKernel

#endif // FLASH_ATTN_BLOCK_CUBE_DN_UNMERGED_ARCH92_NEW_H_
