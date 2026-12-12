# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""W8A8 shared and routed scale residency.

Derived from the CANN Open Software licensed MegaMoE implementation.
"""

from ..common.geometry import TILE_M, TILE_N, ceil_div
from .tile_layout import SharedL1Layout


class RoutedResidentScaleLayout(SharedL1Layout):
    @property
    def geometry(self):
        rows, columns = TILE_M, TILE_N
        tile_k = 256  # Routed A/B data tiles keep two K128 MMAD steps.
        free_bytes = 262144 - (rows + columns) * tile_k
        groups = min(free_bytes // (rows + columns), 65536 // rows, 65536 // columns)
        window_tiles = min(ceil_div(self.problem_k, tile_k), groups * 32 // tile_k)
        return rows, tile_k, window_tiles * tile_k
