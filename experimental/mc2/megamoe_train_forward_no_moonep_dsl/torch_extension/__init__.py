# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Public PyTorch entry points for fixed-owner MegaMoE training."""

import sys

from .op_dsl import megamoe_train_forward_no_moonep_dsl as _implementation

# The wheel entry point exports the module under the operator directory name.
megamoe_train_forward_no_moonep_dsl = sys.modules[__name__]
__all__ = ["megamoe_train_forward_no_moonep_dsl"]


def __getattr__(name):
    if name not in _implementation.__all__:
        raise AttributeError(name)
    return getattr(_implementation, name)
