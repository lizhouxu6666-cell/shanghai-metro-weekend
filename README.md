# 上海地铁站周边人流的工作日与周末差异

回归分析课程作业的数据与代码。研究问题是：2022 年 8 月，上海 341 个地铁站周边的人流在周末比工作日多还是少，哪些站变化最大，以及同济大学、五角场、陆家嘴、人民广场四站的差别。

## 数据来源

原始数据来自：

> Zhang, Z. (2026). *Metro Ridership and Built Environment Dataset with Streetscape Perception Features (Shanghai)*. Mendeley Data, V1. https://doi.org/10.17632/wvnwz4pzx9.1

本仓库只使用了其中的 `Mobile phone signaling data-August 2022.xlsx`，文件内容未做修改。原数据集采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可。`results/` 和 `figures/` 中的文件是本项目基于该数据计算得到的派生结果。

原表字段：

| 字段 | 说明 |
| --- | --- |
| `StationNam` | 站点名称 |
| `date` | 日期，整数格式（如 20220801） |
| `SUM_dayall1` | 站点周边日人流指标（手机信令叠加统计，原始单位；数据包未说明去重规则和缓冲区半径） |
| `FREQUENCY` | 叠加统计中的计数字段，本项目未使用 |

样本为 341 站 × 31 天 = 10,571 条记录，每站日期完整。2022 年 8 月有 23 个工作日、8 个周末日，没有法定节假日调休。

## 文件结构

```
data/        原始数据（xlsx）
results/     分析结果
figures/     论文图表（PDF 与 PNG）
fetch_data.py    从 Mendeley 重新下载原始数据
check_data.py    检查唯一性、缺失值、日期完整性
check_dups.py    找出逐日数值完全相同的站点
analysis.py      主分析：汇总、回归、排名、稳健性检验、作图
```

`results/` 中各文件：

| 文件 | 内容 |
| --- | --- |
| `station_summary.csv` | 每站一行：工作日日均、周末日均、绝对差 Δ、相对变化率 R、有效天数、四个完整周的 R、同向周数、名次 |
| `top10_up.csv` / `top10_down.csv` | 按 R 排序的升幅、降幅前 10 名 |
| `case_summary.csv` | 四个案例站汇总 |
| `case_weekly_delta.csv` / `case_weekly_R.csv` | 四个案例站逐周的变化量与变化率 |
| `results.json` | 全部回归系数、标准误、置信区间和稳健性检验数值 |

## 方法概要

- 站点固定效应模型 `Y_it = α_i + β·Weekend_t + ε_it`，另做加入周固定效应的版本。
- 所有站点共享同一组日期，只有 4 个周末，因此面板模型标准误按日期聚类；总体区间另用 341 站逐日均值序列加 Newey–West 标准误（滞后 3 阶）。
- 排名指标：Δ = 周末日均 − 工作日日均；R = Δ / 工作日日均。
- 四站交互项模型在四站子样本上估计，以陆家嘴为参照。
- 稳健性检验：逐周复核、留一周检验、排名口径对比、剔除重复序列、对数因变量。

## 复现

需要 Python 3.12。在仓库根目录运行：

```bash
pip install -r requirements.txt
python check_data.py
python analysis.py
```

`analysis.py` 会重新生成 `results/` 和 `figures/` 下的全部文件。
