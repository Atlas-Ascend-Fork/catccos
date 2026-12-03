# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Isolated negative observations; require an external armed-phase timeout."""

import argparse
import struct
from catlass import tla
from catccos import tla_dist
import test_sync as common


@tla.kernel
def negative(counter: tla.Tensor, kind: tla.Constexpr[str]):
    with tla.vector():
        if tla.const_expr(kind == 'wait-never'):
            slot = tla.tile_view(counter, tla.make_shape(1, 1), tla.make_coord(0, 0))
            tla_dist.wait_until(slot, 1)
        else:
            tla_dist.sync_all(
                tla_dist.params.SyncTransport.MTE if kind == 'missing-rank' else tla_dist.params.SyncTransport.UDMA
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--case', required=True, choices=('wait-never', 'missing-rank', 'udma-missing-rank', 'epoch-overflow')
    )
    kind = parser.parse_args().case
    from test_remote_copy_mte import initialized_runtime as mte
    from test_remote_copy_udma import initialized_runtime as udma

    with mte() if kind in ('wait-never', 'missing-rank') else udma() as runtime:
        with runtime.allocations() as allocate:
            counter = allocate((1, 16), runtime.torch.int32)
            counter.zero_()
            view = common._view(counter)
            artifact = common._compile(runtime, negative, (view, kind))
            if kind == 'epoch-overflow':
                _, seeded, _ = common._arena_copy(runtime, write=2**64 - 1)
                _, readback, _ = common._arena_copy(runtime)
                if seeded != readback:
                    raise AssertionError('epoch seed readback mismatch')
            runtime.torch.npu.synchronize()
            runtime.shmem.barrier_all()
            common._record(f'EXPECTED_{"REJECTION" if kind == "epoch-overflow" else "HANG"} {kind} rank={runtime.rank}')
            if runtime.rank == 0 or kind in ('wait-never', 'epoch-overflow'):
                try:
                    artifact(view, block_num=1)
                    common._record(f'NEGATIVE_LAUNCHED {kind} rank={runtime.rank}')
                    runtime.torch.npu.synchronize()
                except Exception as error:
                    if kind == 'epoch-overflow':
                        _, raw, offset = common._arena_copy(runtime)
                        if struct.unpack_from('<Q', raw, offset)[0] != 2**64 - 1:
                            raise AssertionError('epoch changed after overflow rejection') from error
                        common._record(f'NEGATIVE_REJECTED {kind} rank={runtime.rank} error={error}')
                    raise
                common._record(f'NEGATIVE_COMPLETED {kind} rank={runtime.rank}')
                raise AssertionError('negative kernel returned')
            runtime.dist.barrier()


if __name__ == '__main__':
    main()
