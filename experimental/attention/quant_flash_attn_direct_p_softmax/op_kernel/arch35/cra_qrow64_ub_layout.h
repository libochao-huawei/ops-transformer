/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_CRA_QROW64_UB_LAYOUT_H_
#define QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_CRA_QROW64_UB_LAYOUT_H_

#include <cstdint>

namespace CraQ64Ub {
// Preserve all steady-state S/P/PS/index/anchor addresses and the final PV
// Fixpipe destination. Only the output conversion destination moves.
constexpr uint32_t ScoreBytes = 3U * 32768U;
constexpr uint32_t CommonBase = ScoreBytes;
constexpr uint32_t CommonBytes = 20864U;
constexpr uint32_t ResultBase = 128U * 1024U;
constexpr uint32_t ResultBytes = 128U * 64U * sizeof(float);
constexpr uint32_t RowsumBase = ResultBase + ResultBytes;
constexpr uint32_t RowsumBytes = 64U * sizeof(float);
constexpr uint32_t OutputBase = RowsumBase + RowsumBytes;
constexpr uint32_t OutputBytes = 64U * 144U * sizeof(uint16_t);
constexpr uint32_t End = OutputBase + OutputBytes;
static_assert(CommonBase + CommonBytes <= ResultBase, "Q64 common/PV overlap");
static_assert(End == 182528U, "Recheck compact Q64 UB extent");
static_assert(OutputBase % 32U == 0U && End % 32U == 0U, "Q64 output and clear chunks must be block aligned");
} // namespace CraQ64Ub
#endif
