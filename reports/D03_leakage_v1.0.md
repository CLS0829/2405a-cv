# D03 跨集合重复泄漏检测报告

## 检测方法
对全部图片计算 MD5，将 val/test 中与 train 内容完全一致的样本标记为跨集合重复。

## 统计

| 集合 | 原始数量 | 与 train 重复 | 与 val 重复(仅) | 去泄漏后数量 |
|---|---:|---:|---:|---:|
| val | 995 | 0 | - | 995 |
| test | 715 | 55 | 9 | 651 |

test 中与开发集（train∪val）重复共 **64** 张，涉及不同内容（md5 组）约 **64** 组。

## 处理方式
- 保留官方 `train.csv/val.csv/test.csv` 不修改，便于与公开基线对照；
- 额外生成 `val_clean.csv`、`test_clean.csv`，评测建议以 clean 集为泛化参考；
- Golden Test Set 抽样排除这些与训练重复的 md5；
- 这是数据集本身的重复问题，非划分脚本产生；未对原始图片做任何删除。

## 复现
```bash
python scripts/dedupe_leakage_d03.py
```

## test 中与 train 重复的样本（前 50 条）

| case 路径 | 标签 | md5 |
|---|---|---|
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1001.jpeg` | OK | `adb6835b24c8` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1002.jpeg` | OK | `c709806994db` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1003.jpeg` | OK | `0ef55c5885f5` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1019.jpeg` | OK | `4d0e3e62ae89` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1020.jpeg` | OK | `8549274af999` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1021.jpeg` | OK | `9fac08f441d0` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1022.jpeg` | OK | `033f2c3cd5e4` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1026.jpeg` | OK | `75e28f04f2fa` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1028.jpeg` | OK | `3b20a1bcf173` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1031.jpeg` | OK | `e238233a9d1c` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1040.jpeg` | OK | `355f9117005a` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1066.jpeg` | OK | `22ec0f424b08` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1069.jpeg` | OK | `33a0b23b1e90` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1077.jpeg` | OK | `37b99d4b316e` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1088.jpeg` | OK | `87da2cb93c2f` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1092.jpeg` | OK | `e65d7b2bf0cc` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1093.jpeg` | OK | `8f921198befe` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1095.jpeg` | OK | `05d1192be741` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1096.jpeg` | OK | `329e01de9631` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1120.jpeg` | OK | `fdda2b47f7f3` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1121.jpeg` | OK | `8afd66573906` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1127.jpeg` | OK | `d483d59988b2` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1132.jpeg` | OK | `2c5a963deac8` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1134.jpeg` | OK | `6e94b2fcc21d` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1137.jpeg` | OK | `3294a72d6896` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1140.jpeg` | OK | `6b4a6fac79dc` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1144.jpeg` | OK | `747aad339988` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1160.jpeg` | OK | `a768100b26d5` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1165.jpeg` | OK | `208661cd0387` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1169.jpeg` | OK | `41bf44e4e128` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1171.jpeg` | OK | `0ed8b2ddda01` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1172.jpeg` | OK | `28a878df519d` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1173.jpeg` | OK | `06df33d7bd22` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1176.jpeg` | OK | `a60299299f55` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1180.jpeg` | OK | `b0aec3ab17a4` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1200.jpeg` | OK | `2637bc714768` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1202.jpeg` | OK | `cb5e50e168db` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1203.jpeg` | OK | `8d290520cafc` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1207.jpeg` | OK | `2c8522382555` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1209.jpeg` | OK | `e169af32d7ac` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1210.jpeg` | OK | `2bed88ec6f87` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1213.jpeg` | OK | `8ab279358cd0` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_1218.jpeg` | OK | `3b61912a4ac9` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_863.jpeg` | OK | `0f8820776fe7` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_864.jpeg` | OK | `35bfd9819859` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_869.jpeg` | OK | `1f426f350069` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_880.jpeg` | OK | `76859edd172d` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_897.jpeg` | OK | `084250ff1569` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_903.jpeg` | OK | `fbae7a64d1cb` |
| `datasets/D03_Casting/raw/casting_data/casting_data/test/ok_front/cast_ok_0_904.jpeg` | OK | `e0e3d9b3f85a` |