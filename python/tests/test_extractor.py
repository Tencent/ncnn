# Copyright 2021 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import gc
import math
import threading
import time
import weakref

import pytest

import ncnn

alloctor = ncnn.PoolAllocator()


def test_extractor():
    with pytest.raises(TypeError, match="No constructor"):
        ex = ncnn.Extractor()

    dr = ncnn.DataReaderFromEmpty()

    net = ncnn.Net()
    net.load_param("tests/test.param")
    net.load_model(dr)

    in_mat = ncnn.Mat((227, 227, 3))
    with net.create_extractor() as ex:
        ex.set_light_mode(True)

        ex.set_blob_allocator(alloctor)
        ex.set_workspace_allocator(alloctor)

        ex.input("data", in_mat)
        ret, out_mat = ex.extract("conv0_fwd")
        assert (
            ret == 0
            and out_mat.dims == 3
            and out_mat.w == 225
            and out_mat.h == 225
            and out_mat.c == 3
        )
        assert out_mat.allocator is None

        ret, out_mat_raw = ex.extract("conv0_fwd", type=1)
        assert ret == 0 and out_mat_raw.allocator is alloctor

        ret, out_mat = ex.extract("output")
        assert ret == 0 and out_mat.dims == 1 and out_mat.w == 1

    out_mat_raw_copy = out_mat_raw.clone()
    assert out_mat_raw_copy.dims == 3 and out_mat_raw_copy.w == 225


def test_extractor_index():
    with pytest.raises(TypeError, match="No constructor"):
        ex = ncnn.Extractor()

    dr = ncnn.DataReaderFromEmpty()

    net = ncnn.Net()
    net.load_param("tests/test.param")
    net.load_model(dr)

    in_mat = ncnn.Mat((227, 227, 3))
    ex = net.create_extractor()
    ex.set_light_mode(True)

    ex.set_blob_allocator(alloctor)
    ex.set_workspace_allocator(alloctor)

    ex.input(0, in_mat)
    ret, out_mat = ex.extract(1)
    assert (
        ret == 0
        and out_mat.dims == 3
        and out_mat.w == 225
        and out_mat.h == 225
        and out_mat.c == 3
    )
    assert out_mat.allocator is None

    ret, out_mat_raw = ex.extract(1, type=1)
    assert ret == 0 and out_mat_raw.allocator is alloctor

    ret, out_mat = ex.extract(2)
    assert ret == 0 and out_mat.dims == 1 and out_mat.w == 1

    # not use with sentence, call clear manually to ensure ex destruct before net
    ex.clear()

    out_mat_raw_copy = out_mat_raw.clone()
    assert out_mat_raw_copy.dims == 3 and out_mat_raw_copy.w == 225


def test_extractor_releases_gil():
    # Another Python thread must keep running while extract is busy.
    dr = ncnn.DataReaderFromEmpty()

    net = ncnn.Net()
    # One thread keeps the call long enough to measure.
    net.opt.num_threads = 1
    net.load_param("tests/test.param")
    net.load_model(dr)

    in_mat = ncnn.Mat((1024, 1024, 3))

    def measure():
        timing = {}
        go = threading.Event()

        def worker():
            with net.create_extractor() as ex:
                ex.input("data", in_mat)
                go.wait()
                start = time.perf_counter()
                timing["ret"], _ = ex.extract("conv0_fwd")
                timing["duration"] = time.perf_counter() - start

        thread = threading.Thread(target=worker)
        thread.start()
        max_gap = 0.0
        last = time.perf_counter()
        go.set()
        while thread.is_alive():
            now = time.perf_counter()
            max_gap = max(max_gap, now - last)
            last = now
        # Count a stall that ended the call before this loop could run.
        max_gap = max(max_gap, time.perf_counter() - last)
        thread.join()
        assert timing["ret"] == 0
        return max_gap, timing["duration"]

    # Holding the GIL stalls this loop for the whole call, so retries
    # only absorb scheduler hiccups on busy CI runners.
    for _ in range(3):
        max_gap, duration = measure()
        if max_gap < duration / 2:
            break
    assert max_gap < duration / 2


def test_extractor_copy():
    net = ncnn.Net()
    assert net.load_param_mem("7767517\n1 1\nInput data 0 1 data\n") == 0
    assert net.load_model(ncnn.DataReaderFromEmpty()) == 0

    for w in (1, 8):
        with net.create_extractor() as ex:
            a = ncnn.Mat((w, 3, 2))
            a.fill(1.0)
            ex.input("data", a)
            ret, b = ex.extract("data")
            assert ret == 0 and b.h == a.h and b.cstep == a.cstep
            a.fill(2.0)
            assert b.channel(1)[0] == 1.0


@pytest.mark.parametrize("reuse", [False, True])
def test_extractor_kvcache(reuse):
    net = ncnn.Net()
    net.opt.use_vulkan_compute = False
    net.opt.use_fp16_storage = False
    net.opt.num_threads = 2
    assert net.load_param_mem(
        "7767517\n"
        "5 8\n"
        "Input q_input 0 1 q\n"
        "Input k_input 0 1 k\n"
        "Input v_input 0 1 v\n"
        "Input cache_input 0 2 past_k past_v\n"
        "SDPA sdpa 5 3 q k v past_k past_v out out_k out_v 6=0.125 7=1\n"
    ) == 0
    assert net.load_model(ncnn.DataReaderFromEmpty()) == 0

    key = value = None
    for start, length in ((0, 5), (5, 1)):
        with net.create_extractor() as ex:
            ex.set_kvcache_max_seqlen_hint(32)
            q = ncnn.Mat((8, length, 2))
            k = ncnn.Mat((8, length, 1))
            v = ncnn.Mat((8, length, 1))
            q.fill(1.0)
            for i in range(length):
                k.row_range(i, 1).fill((start + i) * 0.25)
                v.row_range(i, 1).fill(float(start + i + 1))
            ex.input("q", q)
            ex.input("k", k)
            ex.input("v", v)
            if key is not None:
                ex.input("past_k", key)
                ex.input("past_v", value)
            ret, output = ex.extract("out")
            assert ret == 0

            if reuse:
                ret_k, out_k = ex.extract("out_k", type=1)
                ret_v, out_v = ex.extract(7, type=1)
            else:
                ret_k, out_k = ex.extract("out_k")
                ret_v, out_v = ex.extract(7)
            assert ret_k == 0 and out_k.cstep >= 8 * 32
            assert ret_v == 0 and out_v.cstep >= 8 * 32
            if reuse and key is not None:
                assert out_k.numpy().ctypes.data == key.numpy().ctypes.data
                assert out_v.numpy().ctypes.data == value.numpy().ctypes.data
            key = out_k if reuse else ncnn.clone_kvcache(out_k)
            value = out_v

    assert key.h == value.h == 6
    weights = [math.exp(i * 0.25) for i in range(6)]
    expected = sum((i + 1) * w for i, w in enumerate(weights)) / sum(weights)
    assert abs(output[0] - expected) < 0.001

    allocator = ncnn.PoolAllocator()
    allocator_ref = weakref.ref(allocator)
    clone = ncnn.clone_kvcache(key, allocator)
    del allocator
    assert allocator_ref() is not None
    assert clone.cstep == key.cstep
    del clone
    gc.collect()
    assert allocator_ref() is None
