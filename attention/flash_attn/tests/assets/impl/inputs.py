#!/usr/bin/python
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Prepare FlashAttn inputs on CPU and dynamic metadata after H2D."""

import logging
import os

import torch

METADATA_INDEX = 10


def customize_inputs(
    q,
    k,
    v,
    block_table=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    sinks=None,
    attn_mask=None,
    metadata=None,
    softmax_scale=1.0,
    mask_mode=0,
    win_left=-1,
    win_right=-1,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    layout_q="BSND",
    layout_kv="BSND",
    layout_out="BSND",
    return_softmax_lse=False,
    dropout_p=0.0,
    seed=None,
    offset=None,
    **kwargs,
):
    for name, tensor in (
        ("cu_seqlens_q", cu_seqlens_q),
        ("cu_seqlens_kv", cu_seqlens_kv),
        ("seqused_q", seqused_q),
        ("seqused_kv", seqused_kv),
        ("sinks", sinks),
        ("seed", seed),
        ("offset", offset),
    ):
        field = f"{name}_values"
        if field in kwargs:
            if tensor is None:
                raise ValueError(f"{field} requires the {name} tensor")
            values = torch.as_tensor(
                kwargs[field], dtype=tensor.dtype, device=tensor.device
            )
            if values.shape != tensor.shape:
                raise ValueError(f"{field} shape does not match {name}")
            tensor.copy_(values)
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
        if layout_kv not in ("PA_BBND", "PA_BNBD", "PA_NZ"):
            raise ValueError("block_table requires a paged KV layout")
        if seqused_kv is None:
            raise ValueError("paged KV requires seqused_kv")
        bs = k.shape[3 if layout_kv == "PA_NZ" else 1 if layout_kv == "PA_BBND" else 2]
        if "block_size" in kwargs and kwargs["block_size"] != bs:
            raise ValueError("block_size does not match the KV tensor shape")
        lengths = seqused_kv.detach().cpu().tolist()
        if block_table.ndim != 2 or block_table.shape[0] != len(lengths):
            raise ValueError("block_table must have one row per KV sequence")
        counts = [(length + bs - 1) // bs for length in lengths]
        if (
            any(length < 0 for length in lengths)
            or max(counts, default=0) > block_table.shape[1]
        ):
            raise ValueError("seqused_kv exceeds block_table capacity")
        physical_pages = k.shape[0]
        if sum(counts) and physical_pages == 0:
            raise ValueError("nonempty KV sequences require physical pages")
        ids = torch.arange(sum(counts), device=block_table.device)
        if ids.numel() > physical_pages:
            logging.warning(
                "FlashAttn block_table maps %d logical pages onto %d physical pages; page IDs will repeat",
                ids.numel(),
                physical_pages,
            )
            ids = ids.remainder(physical_pages)
        order = kwargs.get("page_order", "sequential")
        if order not in ("sequential", "reverse"):
            raise ValueError(f"Unknown page_order: {order}")
        if order == "reverse":
            ids = ids.flip(0)
        block_table.fill_(-1)
        start = 0
        for batch, count in enumerate(counts):
            block_table[batch, :count] = ids[start : start + count]
            start += count
    if attn_mask is not None and mask_mode in (3, 4):
        attn_mask.copy_(torch.ones_like(attn_mask).triu(diagonal=1))


def metadata_slot_declared(tensor_dtypes):
    if (
        not isinstance(tensor_dtypes, (tuple, list))
        or not 11 <= len(tensor_dtypes) <= 13
    ):
        raise ValueError(
            "tensor_dtypes must include the FlashAttn metadata slot and optional seed/offset slots"
        )
    return tensor_dtypes[METADATA_INDEX] is not None


def build_metadata_arguments(q, k, v, kwargs):
    layout_q, layout_kv = kwargs["layout_q"], kwargs["layout_kv"]
    if layout_q not in ("BSND", "BNSD", "TND"):
        raise ValueError(f"unsupported layout_q: {layout_q}")
    if layout_kv not in ("BSND", "BNSD", "TND", "PA_BBND", "PA_BNBD", "PA_NZ"):
        raise ValueError(f"unsupported layout_kv: {layout_kv}")
    batch_size = kwargs.get("batch_size")
    if batch_size is None and layout_q != "TND":
        batch_size = q.shape[0]
    arguments = dict(
        num_heads_q=int(q.shape[1 if layout_q in ("TND", "BNSD") else 2]),
        num_heads_kv=int(
            k.shape[1 if layout_kv in ("TND", "BNSD", "PA_BNBD", "PA_NZ") else 2]
        ),
        head_dim=int(q.shape[-1]),
        head_dim_v=int(
            v.shape[2] * v.shape[4] if layout_kv == "PA_NZ" else v.shape[-1]
        ),
        cu_seqlens_q=kwargs["cu_seqlens_q"],
        cu_seqlens_kv=kwargs["cu_seqlens_kv"],
        seqused_q=kwargs["seqused_q"],
        seqused_kv=kwargs["seqused_kv"],
        batch_size=batch_size,
        max_seqlen_q=kwargs["max_seqlen_q"],
        max_seqlen_kv=kwargs["max_seqlen_kv"],
        mask_mode=kwargs["mask_mode"],
        win_left=kwargs["win_left"],
        win_right=kwargs["win_right"],
        layout_q=layout_q,
        layout_kv=layout_kv,
        layout_out=kwargs["layout_out"],
    )
    # Pre-dropout packages do not accept this keyword, even when it is zero.
    if kwargs.get("dropout_p", 0.0) != 0.0:
        arguments["dropout_p"] = kwargs["dropout_p"]
    return arguments


def npu_preprocess(
    q,
    k,
    v,
    block_table=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    sinks=None,
    attn_mask=None,
    metadata=None,
    softmax_scale=1.0,
    mask_mode=0,
    win_left=-1,
    win_right=-1,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    layout_q="BSND",
    layout_kv="BSND",
    layout_out="BSND",
    return_softmax_lse=False,
    dropout_p=0.0,
    seed=None,
    offset=None,
    **kwargs,
):
    """Build dynamic metadata after H2D and before timing or graph capture."""
    if metadata is not None:
        return None
    if not metadata_slot_declared(kwargs["tensor_dtypes"]):
        return None
    if os.getenv("FLASH_ATTN_METADATA_TARGET"):
        from flash_attn_metadata_host import flash_attn_metadata
    else:
        import cann_ops_transformer  # noqa: F401

        flash_attn_metadata = torch.ops.cann_ops_transformer.flash_attn_metadata

    arguments = dict(locals())
    arguments["batch_size"] = kwargs.get("batch_size")
    generated = flash_attn_metadata(**build_metadata_arguments(q, k, v, arguments))
    if generated is None or generated.numel() == 0:
        raise ValueError("flash_attn_metadata returned empty metadata")
    return {"metadata": generated.to(device=q.device)}
