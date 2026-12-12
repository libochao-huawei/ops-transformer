# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Fill TTK auxiliary tensors in place after CSV allocation."""

import logging

import torch


def hook_args(args, kwargs):
    """Align the positional arguments TTK builds from the installed FlashMla schema."""
    dtypes = kwargs.get("tensor_dtypes")
    if len(args) == 17:  # 8 tensors and 9 attributes before sinks and BAND.
        if not isinstance(dtypes, (list, tuple)) or len(dtypes) != 8:
            raise ValueError(
                "This FlashMla package needs 8 tensor slots. Generate --suite smoke_legacy."
            )
        if kwargs.pop("sinks", None) is not None:
            raise ValueError("This FlashMla package does not support sinks")
        if kwargs.pop("win_left", -1) != -1 or kwargs.pop("win_right", -1) != -1:
            raise ValueError("This FlashMla package does not support window arguments")
        # Insert sinks before attn_mask and the two windows after mask_mode.
        return (*args[:6], None, *args[6:11], -1, -1, *args[11:])
    if len(args) == 20 and isinstance(dtypes, (list, tuple)) and len(dtypes) != 9:
        raise ValueError("This FlashMla package needs 9 tensor slots including sinks")
    return args


def customize_inputs(
    q,
    k_cache,
    block_table=None,
    cache_seqlens=None,
    cu_seqlens_q=None,
    seqused_q=None,
    sinks=None,
    attn_mask=None,
    metadata=None,
    head_dim_v=512,
    softmax_scale=1.0,
    mask_mode=0,
    win_left=-1,
    win_right=-1,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    layout_q="BSND",
    layout_kv="PA_BBND",
    layout_out="BSND",
    return_softmax_lse=False,
    **kwargs,
):
    arguments = dict(locals())
    arguments.pop("kwargs")
    for name, tensor in (
        ("cache_seqlens", cache_seqlens),
        ("cu_seqlens_q", cu_seqlens_q),
        ("seqused_q", seqused_q),
        ("sinks", sinks),
    ):
        field = f"{name}_values"
        if field in kwargs:
            if tensor is None:
                raise ValueError(f"{field} requires the {name} tensor")
            value = torch.as_tensor(
                kwargs[field], dtype=tensor.dtype, device=tensor.device
            )
            if value.shape != tensor.shape:
                raise ValueError(f"{name}_values shape does not match {name}")
            tensor.copy_(value)
    if "block_table_values" in kwargs:
        if block_table is None:
            raise ValueError("block_table_values requires block_table")
        values = torch.as_tensor(
            kwargs["block_table_values"],
            dtype=block_table.dtype,
            device=block_table.device,
        )
        if values.shape != block_table.shape:
            raise ValueError("block_table_values shape does not match block_table")
        block_table.copy_(values)
    elif block_table is not None:
        if cache_seqlens is None:
            raise ValueError("block_table requires cache_seqlens")
        block_size = int(
            k_cache.shape[
                3 if layout_kv == "PA_NZ" else 1 if layout_kv == "PA_BBND" else 2
            ]
        )
        lengths = cache_seqlens.detach().cpu().tolist()
        if block_table.ndim != 2 or block_table.shape[0] != len(lengths):
            raise ValueError("block_table must have one row per cache sequence")
        counts = [(int(length) + block_size - 1) // block_size for length in lengths]
        if (
            any(length < 0 for length in lengths)
            or max(counts, default=0) > block_table.shape[1]
        ):
            raise ValueError("cache_seqlens exceeds block_table capacity")
        table = torch.full_like(block_table, -1)
        page_order = kwargs.get("page_order", "sequential")
        if page_order not in ("sequential", "reverse"):
            raise ValueError(f"Unknown page_order: {page_order}")
        physical_pages = k_cache.shape[0]
        if sum(counts) and physical_pages == 0:
            raise ValueError("nonempty cache sequences require physical pages")
        page_ids = torch.arange(sum(counts), device=table.device)
        if page_ids.numel() > physical_pages:
            logging.warning(
                "FlashMla block_table maps %d logical pages onto %d physical pages; page IDs will repeat",
                page_ids.numel(),
                physical_pages,
            )
            page_ids = page_ids.remainder(physical_pages)
        if page_order == "reverse":
            page_ids = page_ids.flip(0)
        offset = 0
        for batch, count in enumerate(counts):
            table[batch, :count] = page_ids[offset : offset + count]
            offset += count
        block_table.copy_(table)
    if attn_mask is not None:
        if mask_mode in (3, 4):
            attn_mask.copy_(torch.ones_like(attn_mask).triu(diagonal=1))

    from .cross_check import enabled, prepare

    if enabled():
        prepare(arguments, kwargs["testcase_name"])
