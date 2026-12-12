# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Byte layout of BF16 token records and route-index staging."""

from ..common.geometry import align
from ..routing.layout import COMBINE_UB_BASE, DispatchLayout, InputLayout


RECORD_STAGE_BYTES = 32 * 1024


class Bf16DispatchLayout(DispatchLayout):
    @property
    def token_bytes(self):
        return self.hidden * 2

    @property
    def scale_bytes(self):
        return 0


class Bf16RouteInputLayout(InputLayout):
    @property
    def tile_tokens(self):
        return max(1, RECORD_STAGE_BYTES // self.dispatch.record_bytes)

    @property
    def stage_bytes(self):
        return 0


def make_route_layouts(config):
    c = config
    dispatch = Bf16DispatchLayout(
        c.tokens,
        c.hidden,
        c.local_experts,
        c.index_bytes,
        align(c.max_tokens * c.index_bytes, 32),
        ub_bytes=COMBINE_UB_BASE,
        ranks=c.ranks,
        topk=c.topk,
    )
    owned, remainder = divmod(c.experts, c.cores)
    send = Bf16RouteInputLayout(
        c.tokens,
        c.hidden,
        c.local_experts,
        c.cores,
        owned,
        0,
        dispatch,
        ranks=c.ranks,
        topk=c.topk,
    )
    extra = send
    if remainder:
        extra = Bf16RouteInputLayout(
            c.tokens,
            c.hidden,
            c.local_experts,
            c.cores,
            owned + 1,
            0,
            dispatch,
            ranks=c.ranks,
            topk=c.topk,
        )
    return dispatch, send, extra
