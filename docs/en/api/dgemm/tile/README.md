# Matrix multiplication tiles

[简体中文](../../../../zh/api/dgemm/tile/README.md)

> [Source](../../../../../include/catccos/dgemm/tile) · [CATCCOS API List](../../README.md) · [Operator examples](../../../operators.md)

Choose separate GM-to-L1 copies for A and B.

## API List

| Component | Description |
| --- | --- |
| [PaddingNZPackedTileCopyTla](padding_nz_packed_tile_copy_tla.md) | On Atlas A2 and Atlas A3, MatMul AllReduce reads each matrix in its original or padded NZ layout according to its padding flag. |
