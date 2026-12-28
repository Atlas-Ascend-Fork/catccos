# 基础类型与通用函数

[English](../../en/api/common.md)

> [代码位置](../../../include/catccos) · [CATCCOS API 列表](README.md) · [算子样例](../operators.md)

构造分布式坐标，计算步长、容量和补齐后的矩阵布局。

## API 清单

| 组件名 | 描述 |
| --- | --- |
| [坐标与布局辅助函数](catccos.md) | 计算多维坐标、偏移和容量，选择是否为矩阵补齐存储。 |
| [DistMatrixCoord / DistGemmCoord](dist_coord.md) | 分别用 `[行, 列, 卡维]` 和 `[M, N, K, 卡维]` 描述矩阵和矩阵乘。描述形状时卡维表示卡数，定位数据时表示卡号。 |
| [SymmMatrixCoord](symm_coord.md) | 用 `[行, 列, 本卡号, 对端卡号]` 描述通信块，分别取出两端的坐标。 |
