/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* Included inside Mxfp4Api. Boundary masks only; V20 arithmetic is unchanged. */
__simd_callee__ inline void V20MaskKeyPair(RegTensor<half>& value, uint16_t firstKey, uint16_t validKeys, half fill,
                                           MaskReg& low64)
{
    if (firstKey >= validKeys) {
        Duplicate(value, fill);
    } else if (static_cast<uint32_t>(firstKey) + 1U >= validKeys) {
        RegTensor<half> padding;
        Duplicate(padding, fill);
        Select(value, value, padding, low64);
    }
}

__simd_callee__ inline void V20MaskFourKeyPairs(RegTensor<half>& c0, RegTensor<half>& c1, RegTensor<half>& c2,
                                                RegTensor<half>& c3, uint16_t firstKey, uint16_t validKeys, half fill,
                                                MaskReg& low64)
{
    V20MaskKeyPair(c0, firstKey, validKeys, fill, low64);
    V20MaskKeyPair(c1, static_cast<uint16_t>(firstKey + 2U), validKeys, fill, low64);
    V20MaskKeyPair(c2, static_cast<uint16_t>(firstKey + 4U), validKeys, fill, low64);
    V20MaskKeyPair(c3, static_cast<uint16_t>(firstKey + 6U), validKeys, fill, low64);
}

template <uint16_t Bank, bool TailQueries>
__simd_callee__ inline void V20StoreDecision(RegTensor<half>& gap, MaskReg& low64, uint16_t validQueries)
{
    RegTensor<half> count;
    if constexpr (TailQueries) {
        if (validQueries == 0U) {
            Duplicate(count, static_cast<half>(-65504.0f));
        } else {
            uint32_t remaining = validQueries;
            MaskReg valid = UpdateMask<half>(remaining);
            Reduce<ReduceType::MAX>(count, gap, valid);
        }
    } else {
        Reduce<ReduceType::MAX>(count, gap, low64);
    }
    MaskReg low1 = CreateMask<half, MaskPattern::VL1>();
    StoreAlign((__ubuf__ half*)(uint64_t)(CraHybrid::DecisionUb + Bank * 32U), count, low1);
}
