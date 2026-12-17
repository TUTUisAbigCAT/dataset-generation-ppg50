# DREAMT 条件 IBI 生成（CUDA 工作流）

基于固定版本 WaveStitch，适配 WatchSleepNet 的 DREAMT IBI 数据接口。每个输入窗口为 `[B, 750 × K, 10]`，其中 `K=window_epochs` 是连续 30 秒睡眠 epoch 的数量，默认 4（25 Hz、120 秒、3000 点）；生成目标为 IBI。九个条件通道依次为 W / Light / REM / Deep、AHI、BMI、AGE、gender_F、gender_M。

**当前实验配置：全部 88 条记录参与训练（含 S092），只在 S092 上逐轮生成评估，按当轮最低 KL 保存 best，不做滑动平均。** 提交 12 组任务使用 `sbatch submit_all88_s092_sweep.sh`，详见 [当前实验说明](docs/all88_s092_sweep.md)。下文保留历史划分、早停和诊断用法；旧运行的冻结配置不会被改写。

网络结构、优化器、epsilon MSE 损失和训练更新公式沿用固定上游版本；本地 S4 慢速 Cauchy 回退计算补齐遗漏的共轭项。新训练通过独立的 `diffusion_schedule.py` 将200步日程的终点累计 alpha 调整到约 `1e-8`，使训练末态更接近采样使用的标准高斯起点；训练与推理使用同一记录日程。采样运行时另修正一处后验噪声系数：使用后验方差的平方根作为标准差；固定上游源码及 `training_utils.py` 不改写。在 `de30ac2` 的数据与 CUDA 设备适配基础上，增加每轮生成验证、loss 数值平均及早停；本地改动纳入源码检查器的逐项白名单。上游来源和许可证说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 50 Hz PPG 生成：DREAMT 2.2.0 PPG 提取（dataset-generation-ppg50）

本仓库从 dataset-generation-30s-apnea（`4d31531`）分出，用来做“直接生成 PPG → 转 IBI → 睡眠分期”；30 秒 IBI + 呼吸事件的实验仍在原仓库，本仓库不改动它。**生成 PPG 用 50 Hz（每 30 秒 1500 点）；转 IBI 时升到 100 Hz 走老师的流程；IBI 为 25 Hz（每 30 秒 750 点）。** 文件：`ppg_extraction.py`、`scripts/extract_ppg.py`、`submit_extract_ppg.sh`。**原始 CSV 只读**，结果写到新文件夹（默认 `/home/yxtao/links/scratch/WatchSleepProcessedDataset/DREAMT22_PPG50`）。

**PPG → IBI（`ppg_extraction.ppg_to_ibi`，真实和生成的 PPG 走同一个函数）：**

1. 连续的 30 秒 epoch 拼成一整段再处理，不按 30 秒切开处理。
2. 每段升到 100 Hz（50 Hz PPG 带宽有限，升采样不增加内容），`nk.ppg_clean(method="elgendi")` + `nk.ppg_peaks`（Elgendi，在除以 5 秒滑动 RMS 的信号上找峰：Elgendi 的阈值用整段输入的均值，整段处理时大幅伪迹会抬高全段阈值、安静段漏检；S002 漏检间期从 5.7% 降到 0.5%），再用三点抛物线插值细化峰位（不需要 500 Hz 上采样）。存下的 50 Hz PPG 只做了抗混叠降采样，带通只在 `ppg_clean` 里做一次，和原始 100 Hz BVP 的处理完全相同。
3. IBI = 相邻峰的时间差。超出 0.3–2.0 s 的间期为坏间期；连续坏间期不超过 2 个且不超过 3 s、两侧都有好间期时，在 25 Hz 网格上用两侧好间期线性插值补上；更长的坏段、段首段尾的坏段、心跳之外的点记 0。好间期和 WatchSleepNet 一样“保持”（每个 25 Hz 点取它所在心跳间期的值）。每个点的状态存在 `ibi_ppg_status`（0 实测、1 插值、2 坏段置 0、3 无心跳）。
4. 切成 750 点的 30 秒 epoch；有效点（实测或插值）不到一半的 epoch，`epoch_ok = False`（分类时置 0，训练生成模型时可在 loss 里 mask）。

阈值都是参数（`--ibi-min`、`--ibi-max`、`--max-fill-intervals`、`--max-fill-seconds`、`--min-valid-fraction`），老师确认后可直接改。

**每个人还存了几种对照，全部和 PSG ECG 的 IBI 比较误差：**

| 字段 | 做法 |
|---|---|
| `ibi_ppg`（主结果） | 存下的 50 Hz PPG → 100 Hz → 上面 1–4 步（生成 PPG 也走这条路） |
| `ibi_ppg_relative` | 同上，另把偏离局部中位数（11 个间期）超过 30% 的间期也算坏间期（能抓到 0.3–2.0 s 范围内的漏检和多检） |
| `ibi_ppg_raw` | 同上，但不插值（所有坏间期置 0，即 WatchSleepNet 的规则） |
| `ibi_ppg100` | 原始 100 Hz BVP 直接走 1–4 步（老师的原始做法，用来确认 50 Hz 没有损失） |
| （只在 report 里） | 换检测器的对照：`ppg50_elgendi`（整段直接 Elgendi，不做幅度归一化）、`ppg50_charlton`（Charlton 的 MSPTDfast）；`--peak-method` 可换主结果的检测器 |
| `ibi_wsn` | WatchSleepNet 原来逐 30 秒处理的方法 |
| `ibi_ecg` | PSG ECG 的 R 峰（参照） |

其他：按 PSG 的 30 秒判读边界切 epoch（只留阶段一致且为 W/N1/N2/N3/R 的 epoch，编码 0–4）；`ppg [n,1500]` 为 E4 BVP 抗混叠降到 50 Hz（不另外滤波、不做归一化）；`events [n,1500,4]`；每个 epoch 的 SQI、手腕运动、平台段、缺失比例。

**E4 与 PSG 的时钟：** 在 DREAMT（2.1.0 和 2.2.0 都一样）里，E4 的时间轴相对 PSG 会漂移并来回滑动，几分钟内可达 1–2 s（2.2.0 只改正了整体的固定偏移）。所以 PPG 心跳与 ECG 心跳的对应关系不是固定延迟，而是逐拍跟踪（`track_beats`/`align_beats`：alpha-beta 跟踪 + 每段按 RR 与 PP 最吻合的心跳对应）。另外：`ecg_rr_jump_fraction`（相邻 RR 变化 > 30% 的比例）> 0.2 记为 `ecg_irregular`（如二联律，腕部脉搏跟不上 ECG 心跳，ECG 不能当 PPG 心跳的参照）；`route_50_vs_100_*` 是 50 Hz 与 100 Hz 两条路在同一时钟上的心跳对比（直接回答 50 Hz 有没有损失，不受 E4 时钟影响）。`scripts/inspect_ppg_subject.py --subject SID ...` 画单人诊断图。

在 Trillium 上（CPU 作业，排队比 GPU 快；**必须从 CPU 登录节点 `trillium.scinet.utoronto.ca` 提交**，每个作业是一整个 192 核节点，全部人并行处理）：

```bash
# 仓库放在 /project/def-plago/yxtao/dataset-generation-ppg50，环境沿用 v2：ln -s ../dataset-generation-v2/.venv .venv
source .venv/bin/activate && pip install "neurokit2==0.2.12" -c constraints_trillium.txt   # 登录节点，只需一次
# 必须带 -c：neurokit2 0.3 会把 numpy 升到 2.x、pandas 升到 3.x，torch 2.3.1 就不能用了；constraints_trillium.txt 锁住环境里已有的版本
SUBJECTS="S002 S092" sbatch submit_extract_ppg.sh    # 先测两个人
sbatch submit_extract_ppg.sh                         # 全部（重交会跳过已完成的人）
sbatch submit_compare_peaks.sh                       # 找峰方法对比（只读提取结果）：现用路线、+correct_artifacts、老师的 50 Hz 清洗→500 Hz→correct_artifacts，均与 ECG 比
```

先看 `report.csv`：`route_50_vs_100_reference_matched` 和 `route_50_vs_100_ibi_median_abs_ms`（50 Hz 的损失）；`ecg_irregular`、`tracked_fraction`、`lag_median_s`；各 IBI 与 ECG 的 `*_mae_ms`、`*_big_error_fraction`（相差 > 100 ms 的比例，只在能跟踪到 ECG 的位置上算，`reference_coverage` 为其比例）；`epoch_ok_fraction`。注意：做分类实验时，生成模型只能用分类训练集里的人训练，否则测试集的人会泄漏进生成数据。

**训练 50 Hz PPG 生成模型（`ppg_training.py`、`scripts/train_ppg.py`、`submit_train_ppg.sh`、`configs/ppg50.json`）：**

- 模型和扩散与 IBI 实验相同：SSSD-S4（4 层 × 64 通道，S4 长度 = 1500），200 步 `linear_power`（末端 alpha_bar 1e-8），只对 PPG 通道做 epsilon-MSE，EMA 0.9999，采样用后验标准差修正后的 DDPM 反向步。S4 里以零步长共享内存注册的 B/P/w 在建模型后复制成独立存储（数值不变；否则优化器原地更新会互相覆盖，检查点也无法读回）。
- 数据：每个窗口 1 个 30 秒 epoch（1500 点），默认只用 `epoch_ok` 的 epoch；12 个通道 = PPG、阶段 one-hot（默认 `stage_condition: n1n2`：W / N1 / N2 / REM / Deep；旧的 checkpoint 没有这个键，按 W / Light = N1+N2 / REM / Deep 的 11 通道加载）、AHI/BMI/AGE z 分数、性别 F/M、呼吸事件 0/1（逐点）。PPG 按窗口归一化：减中位数，除以 1–99% 分位范围的一半，截断到 ±3。
- **选模不用 S092：** 验证集默认从提取报告里自动选 8 人（ECG 心律正常、PPG 质量好、E4 时钟与 PSG 相差 ≤ 3 s，S092 永远不选），按 AHI 均匀分布，每人 32 个窗口，仍参与训练（`held_out: false`，与之前的协议一致）。每个 epoch 用 EMA 模型生成这些窗口，生成和真实 PPG 都经 `ppg_to_ibi` 转成 IBI，按每人 IBI 分布的 Wasserstein-1 距离（ms）的平均选 `best.pt`；`metrics.csv` 还记录 IBI 均值偏差、有效比例、每窗心跳数、频谱差。
- 输出：`<output_root>/ppg50_<job id>/` 下的 `config.json`、`run_summary.json`（参与者、窗口数、验证集及选择理由、归一化参数）、`metrics.csv`、`best.pt`、`last.pt`、`state.pt`（续训）、`validation/epoch_XXX.npz`、`source/`。

```bash
python -B scripts/train_ppg.py --check-only             # 登录节点：检查数据、验证集和模型形状
# GPU debugjob 里快速测试：2 个短 epoch（每个 50 步，验证每人 4 个窗口），再续训 1 个
python -B scripts/train_ppg.py --output-dir /home/yxtao/links/scratch/dataset-generation-ppg50/runs/smoke --epochs 2 --max-steps-per-epoch 50 --validation-windows 4
python -B scripts/train_ppg.py --resume /home/yxtao/links/scratch/dataset-generation-ppg50/runs/smoke --epochs 3
sbatch submit_train_ppg.sh                               # trig-login01 提交；4 小时，3.5 小时时自动暂停保存（默认 300 个 epoch，约需 3–4 个 job，下面的循环一次排好）
sbatch submit_train_ppg.sh /home/yxtao/links/scratch/dataset-generation-ppg50/runs/ppg50_<JOB>   # 续训（已完成的 epoch 都保留）
# 一次排好几段续训：每段在上一段结束后自动开始
J=$(sbatch --parsable submit_train_ppg.sh); R=/home/yxtao/links/scratch/dataset-generation-ppg50/runs/ppg50_$J
for i in 1 2 3; do J=$(sbatch --parsable --dependency=afterany:$J submit_train_ppg.sh $R); done
```

**整晚生成 50 Hz PPG 并检查质量（`ppg_generation.py`、`scripts/generate_ppg_nights.py`、`scripts/plot_ppg_quality.py`、`submit_generate_ppg_nights.sh`）：**

- 每个人的每个 30 秒 epoch 独立生成（与 IBI 整晚生成相同的做法），条件用这个人真实的睡眠分期、AHI/BMI/AGE/性别和逐点呼吸事件。
- **默认只生成 PPG 并比较质量，不转 IBI。** 生成和真实的每个窗口先统一尺度（减中位数、除以 1–99% 范围的一半；生成的是归一化单位，真实的是 E4 原始幅度，而 `disimilarity` 随幅度变化），再升到 100 Hz、`nk.ppg_clean` 后算：`nk.ppg_quality` 的 `templatematch`（越接近 1 越好）和 `disimilarity`（越小越好）、偏度和峰度（Elgendi 2016，偏度是最好的单项 PPG 质量指标）、1–2.25 Hz 占 0–8 Hz 的功率比、30 秒内的心跳数。每人给出生成与真实的中位数、W1、KS、`templatematch` 低于 0.9/0.8 的比例，以及按睡眠分期的结果。默认不做重新生成（看模型的原始输出）；`--quality-threshold 0.8` 可让 SQI 低的窗口重新生成。
- **`--ibi`：** 另外把每个窗口单独转成 25 Hz IBI（真实 PPG 同样处理）、做呼吸事件的对照生成（同一噪声，事件通道全 0），并写出 WatchSleepNet 格式的 `night_npz/`、`night_npz_real/`。
- 检查点先复制到输出文件夹再使用（训练继续更新 `best.pt` 也不会混用两个模型）；重交同一命令会接着做没完成的人。训练现在每 10 个 epoch 另存 `checkpoints/epoch_XXX.pt`。

```bash
python -B scripts/generate_ppg_nights.py --run RUN_DIR --output-dir OUT --check-only      # 登录节点
sbatch submit_generate_ppg_nights.sh RUN_DIR [LABEL]                                     # 默认 best.pt，只做质量
sbatch submit_generate_ppg_nights.sh RUN_DIR e050 epoch050.pt                             # 指定检查点（第 3 个参数；Trillium 的 sbatch 不传环境变量，CHECKPOINT=... sbatch 无效）
python scripts/plot_ppg_quality.py OUT                                                   # -> OUT/quality_comparison.png
python scripts/analyze_ppg_quality.py OUT [OUT2 ...] --labels e050 e146               # 全体 + 按分期（W/N1/N2/Light/Deep/REM）：分布、质量分档、同一 epoch 一致性、C2ST AUC
python scripts/ppg_nights_to_ibi.py --nights OUT --workers $(nproc)                    # 已生成的 PPG（和真实 PPG）逐窗口转 IBI 并比较，不用 GPU；另写 WatchSleepNet 格式整夜文件
python scripts/ibi_kde_spectrum.py --ibi OUT/ibi_elgendi_local_fix --workers $(nproc)    # 上一步的 IBI：IBI 的 KDE、FFT 频谱、心率图，各出全部与分 stage 两张（--extra-figures 另出整夜频谱、HRV、stage 差异；--plot-only DIR 只重画），只读
python scripts/ibi_kde_spectrum.py --ibi OUT/ibi_elgendi_local_fix --workers $(nproc) --stages 4   # 同上，按分类器的四类 W / Light (N1+N2) / Deep / REM，输出在 kde_spectrum_4stages，不覆盖五类的结果
```

**分期替换实验：每折一个生成器（`scripts/make_fold_configs.py`，分类部分在 [ibi-sleep-staging](https://github.com/TUTUisAbigCAT/ibi-sleep-staging)）：**

- 第 k 折的分类器在这一折的 test 参与者上测试，所以第 k 折的生成器不能见过他们。`make_fold_configs.py` 读 ibi-sleep-staging 的 `folds.json`（只读），以 `configs/ppg50.json`（N1/N2 分开，300 epoch）为基础，每折写一份 `fold<k>.json`（`exclude_subjects` = 这一折的 test 参与者，其余不变）和 `fold<k>_train.txt`（这一折分类器的训练参与者，也就是要用这个生成器生成的整夜）；已有的文件不覆盖。
- `submit_train_ppg.sh RUN_DIR CONFIG`：`RUN_DIR` 还没有开始时用 `CONFIG` 新建，已经开始后同一条命令接着训练（用 run 自己的 `config.json`），所以每折可以一次排好 4 段；训完后多出来的那段会直接结束。
- 每折只生成训练参与者的整夜，再用与真实 IBI 相同的 `ppg_nights_to_ibi.py`（`elgendi_local_fix`）转 IBI，得到 `nights/ppg50n1n2_fold<k>_best/ibi_elgendi_local_fix/night_npz`，即 ibi-sleep-staging `make_replacement_sets.py --generated` 的输入。

```bash
python scripts/make_fold_configs.py      # 默认读 /home/yxtao/links/scratch/ibi-sleep-staging/folds.json，写到 $C
C=/home/yxtao/links/scratch/dataset-generation-ppg50/fold_configs
for k in 0 1 2 3 4; do python -B scripts/train_ppg.py --config $C/fold$k.json --check-only > $C/fold${k}_check.txt && echo "fold $k ok"; done   # 登录节点检查：每折都要 ok（验证集够 8 人）；skipped_subjects 里是这一折的 test 参与者
RUNS=/home/yxtao/links/scratch/dataset-generation-ppg50/runs
for k in 0 1 2 3 4; do                   # 5 个生成器，各排 4 段（每段 3.5 小时）
  R=$RUNS/ppg50n1n2_fold$k
  J=$(sbatch --parsable submit_train_ppg.sh $R $C/fold$k.json)
  for i in 1 2 3; do J=$(sbatch --parsable --dependency=afterany:$J submit_train_ppg.sh $R $C/fold$k.json); done
done
python scripts/validation_by_stage.py $RUNS/ppg50n1n2_fold{0,1,2,3,4}   # 训练中或训练后（登录节点，只读）：按分期（W/N1/N2/Deep/REM）比较验证窗口的 W1、心率、SDNN、RMSSD，生成 vs 真实，写到新文件夹
# 某一折训完（RUN_DIR/status.json 为 completed）后：生成这一折训练参与者的整夜（排两段，没做完的人会接着做），再转 IBI
k=0; R=$RUNS/ppg50n1n2_fold$k
J=$(sbatch --parsable submit_generate_ppg_nights.sh $R best best.pt --subjects $(cat $C/fold${k}_train.txt))
sbatch --dependency=afterany:$J submit_generate_ppg_nights.sh $R best best.pt --subjects $(cat $C/fold${k}_train.txt)
python scripts/ppg_nights_to_ibi.py --nights /home/yxtao/links/scratch/dataset-generation-ppg50/nights/ppg50n1n2_fold${k}_best --workers $(nproc)
```

**个人基线条件（`participant_condition: "baseline"`，`configs/ppg50_baseline.json`）：**

- ibi-sleep-staging 的 `condition_r2.py` 在真实数据上检验过：AHI、BMI、年龄、性别几乎预测不了一个人的心率水平（按参与者交叉验证 R² ≈ 0），而这个人自己整晚的水平能解释约 64%。
- 打开后，AHI/BMI/AGE/性别这 5 个通道换成 2 个：整晚 30 秒窗口平均 IBI（ms）的中位数、窗口 log SDNN 的中位数，都按训练参与者做 z-score。睡眠分期（N1/N2 分开）和呼吸事件通道不变，其余配置与 `configs/ppg50.json` 相同。没有这个键的配置和旧 checkpoint 仍按 `"demographics"`。
- 基线由 ibi-sleep-staging 的 `experiments/participant_baseline.py` 从真实 IBI 整夜算出（与 `condition_r2.py` 相同的窗口规则，只用窗口是否已评分，不用分期本身）。文件的 sha256 存进 checkpoint 的 scaler，文件之后再改，生成时会报错。文件里没有的人会被跳过（`run_summary.json` 的 `skipped_subjects`）。
- AHI 仍然从 participant_info.csv 读，只用于挑验证参与者和写进整夜文件，不进模型。

```bash
B=/home/yxtao/links/scratch/dataset-generation-ppg50/participant_baseline/baseline.csv   # 先在 ibi-sleep-staging 生成
CB=/home/yxtao/links/scratch/dataset-generation-ppg50/fold_configs_baseline
python scripts/make_fold_configs.py --base configs/ppg50_baseline.json --output-dir $CB
k=0; R=$RUNS/ppg50base_fold$k            # 其余与上面相同：训练（4 段）、生成、转 IBI
```

## 30 秒窗口 + 呼吸事件条件（dataset-generation-30s-apnea）

本仓库从 dataset-generation-v2（`3aaea1b`）分出，只做三件事，**原始数据和已有 NPZ 不改**，归一化与缺失值策略沿用推荐配置（`preserve`，0–2 s 线性映射到 [−1, 1]）：

1. **呼吸事件标签**（`apnea_labels.py`、`scripts/build_apnea_labels.py`）：DREAMT_PIBI_SE 的 NPZ 里没有呼吸事件。脚本在原始 100 Hz CSV 上重放 WatchSleepNet 生成 NPZ 时的步骤（去掉 Missing/P、按原脚本的下标裁剪、逐个 30 秒 epoch 找阶段一致的片段、每 4 点取 1 点），得到每个 25 Hz 样本对应的 CSV 行，再读出 Obstructive_Apnea、Central_Apnea、Hypopnea、Multiple_Events 四列。**只有当重放出的睡眠阶段序列和长度与 NPZ 完全一致时才写出**，结果放在单独的文件夹（每人一个 sidecar NPZ，记录所对应 NPZ 的 SHA-256；NPZ 一旦变化，训练会直接报错）。
2. **第 11 个条件通道** `apnea_event`：配置里的 `apnea_condition` 打开后，每个样本 0/1（四种事件任一发生 = 1，可用 `event_columns` 只选其中几种），和睡眠阶段 one-hot 一样不做缩放；放在最后一个通道，原来 10 个通道的位置不变。不写 `apnea_condition` 时仍是原来的 10 通道，所以旧的 2 分钟 checkpoint 也能用本仓库生成。
3. **30 秒窗口**（`window_epochs: 1`）、**全部 88 人整晚生成**（`scripts/generate_all_nights.py`）和 **与 2 分钟模型的对比**（`scripts/compare_night_generations.py`）。整晚生成时每个窗口独立生成后拼接，每个 epoch 只生成一次；2 分钟模型末尾不足 4 个 epoch 的部分用对齐到末尾的窗口补齐。

配置：`configs/dreamt_30s_apnea.json`（主实验）、`configs/dreamt_30s.json`（30 秒、不加事件，用来单独看呼吸事件条件的作用）。除窗口长度和事件通道外与 `configs/dreamt_recommended.json` 相同（训练 batch 8、50 轮、S092 上按 KL 选 best；验证 batch 改为 32，每次调用的样本数与 2 分钟 × 8 相同）。

在 Trillium 上的运行顺序（仓库放在 `/project/def-plago/yxtao/dataset-generation-30s-apnea`，可直接复用 v2 的环境：`ln -s ../dataset-generation-v2/.venv .venv`）：

```bash
sbatch submit_apnea_labels.sh            # 1. 生成呼吸事件 sidecar，先看 report.csv（全部 status=written、事件数/睡眠小时 与 AHI 的相关）
sbatch submit_30s_apnea.sh               # 2. 训练 30 秒 + 呼吸事件模型（可加 --dependency=afterok:<上一步的 job id>）
sbatch --export=ALL,CONFIG=configs/dreamt_30s.json submit_30s_apnea.sh   # 可选：不加事件的 30 秒对照
# 3. 两个模型各自生成全部 88 人整晚（任务超时可原样重交，已完成的人会跳过）
sbatch --export=ALL,RUN=/home/yxtao/links/scratch/dataset-generation-30s-apnea/runs/dreamt_30s_apnea_<JOB>,LABEL=30s_apnea submit_generate_nights.sh
sbatch --export=ALL,RUN=/home/yxtao/links/scratch/dataset-generation-v2/runs/dreamt_recommended_1346112,LABEL=2min submit_generate_nights.sh
sbatch submit_compare_nights.sh          # 4. 对比，结果在 nights/compare_2min_vs_30s_apnea/report.md 和图
```

对比只在“所有模型都生成了、且真实 IBI 有观测（> 0）”的同一批位置上计算：全体合并 W1/KS、每人 W1（配对 Wilcoxon）、每个 30 秒 epoch 内的 W1、四个睡眠阶段、有/无呼吸事件的 epoch、每人“事件期平均 IBI − 非事件期平均 IBI”的真实值与生成值、整晚 Welch PSD 的 VLF/LF/HF 差（dB）、窗口接缝处的跳变；事件模型另报告同一噪声下把事件通道置 0 前后的差（事件通道本身的作用）。

注意：dreamt_recommended_1346112 训练时 EMA 因冻结配置的 bug 没有生效（已在 v2 `3aaea1b` 修复），而本仓库的 30 秒配置会启用 EMA。如果已有修复后重训的 2 分钟推荐配置，请用它作为对比基线，这样两边只差窗口长度和事件通道。

## v2 修订（dataset-generation-v2）

本仓库在原仓库 `TUTUisAbigCAT/dataset-generation`（commit `ce31920`）的基础上，按 [代码修改指南](docs/代码修改指南.md) 修改，完整变更见 [CHANGES_v2.md](CHANGES_v2.md)。**所有新功能默认关闭**，`dataset_config.json` 与旧运行逐位一致；新功能集中在 `configs/dreamt_recommended.json`：

- **评估用 EMA**：`training_ema.decay`（推荐 0.9999）。验证和验证器保存的 checkpoint 使用权重的指数滑动平均；训练本身不变。
- **逐轮 checkpoint**：`validation.save_epoch_checkpoints: true` 时保存 `validation/epoch_NNNN/model.pth`；`compare_s092_sweep_best.py --checkpoint-epoch N` 可用任意 seed 复评任意一轮。
- **整夜生成的缺失标记**：`generate_night.py --missing-threshold-seconds 0.2` 把模型生成的 0 附近那一簇值写成 DREAMT 缺失标记 0（默认关闭，仍对负值报错）。
- **阶梯结构诊断**：每轮 `metrics.json` 的 `diagnostics.ibi_structure` 报告 Wasserstein-1 与 25 Hz 平台结构，只做诊断、不参与选模型。
- **留出受试者**：`scripts/make_holdout_split.py` 生成 S092 只在验证集中的划分和配置。
- 修复了原仓库测试套件中 14 个已有的失败（测试未随代码更新），统一了环境说明。

v2.1 按 [诊断与修改指南（精简版）](docs/诊断与修改指南_精简版.md) 继续修改（原始数据不改，归一化沿用 [−1,1]，缺失值策略沿用 `preserve`）：

- **任意受试者评估**：`scripts/evaluate_subject_windows.py --subjects S092 S002 ...`，结果可用 `plot_s092_all_windows_kde.py --folder subject_<SID>` 画图。
- **条件有效性验证**：`scripts/check_condition_effect.py`，判断睡眠阶段和人口学条件是否足以引导生成。
- **评估指标扩充**：每轮报告合并 W1、KS、按睡眠阶段的 W1 和心率变异性；`validation.selection_metric` 可额外按 W1 / KS / composite 保存 checkpoint。
- **学习率调度与梯度裁剪**（`training_schedule`）、**模型尺寸可配置**（`model`），训练结束额外保存 `model_ema.pth`。
- 配置：`configs/dreamt_b1.json`（推荐配置 + 学习率调度 + W1 选模）、`configs/dreamt_large.json`（再加 8 层、128 通道）；去重 sweep：`configs/sweep_v3.json` + `submit_sweep_v3.sh`。

推荐配置的重训（Trillium GPU 子集群，登录节点 `trig-login01`，在仓库目录下提交）：

```bash
sbatch submit_v2_gpu_tests.sh                              # 先在 GPU 上跑完整测试
sbatch submit_v2_recommended.sh                            # EMA + preserve + S4 dropout 0.03，默认 50 epochs
sbatch --export=ALL,CONFIG=configs/dreamt_b1.json submit_v2_recommended.sh     # 加学习率调度与 W1 选模
sbatch --export=ALL,CONFIG=configs/dreamt_large.json submit_v2_recommended.sh  # 再加大模型
sbatch submit_sweep_v3.sh                                  # 去重 dropout sweep（5 个数组任务）
sbatch --export=ALL,EPOCHS=100 submit_v2_recommended.sh    # 仅当 100 轮能在 24 小时内跑完
```

评估与条件检查（登录节点上用 `--check-only` 先检查数据；正式运行需要 GPU）：

```bash
python scripts/evaluate_subject_windows.py --checkpoint RUN/training/best_kl_model.pth \
    --config RUN/workspace/dataset_config.json --subjects S092 S002 S010 --output-dir OUT_EVAL
python scripts/check_condition_effect.py --checkpoint RUN/training/best_kl_model.pth \
    --config RUN/workspace/dataset_config.json --subject S092 --subjects S092 S002 S010 S020 --output-dir OUT_COND
```

- Trillium 单个作业最长 24 小时，而 `run_dreamt.py` 不支持断点续训，所有 epoch 和最后的评估必须在一个作业内完成。可用 `sacct -j <旧作业号> --format=JobID,Elapsed` 查看以往 50 轮的耗时再决定轮数。
- 作业内 `$HOME` 与 `$PROJECT` 只读：训练输出写到 scratch（`/home/yxtao/links/scratch/dataset-generation-v2/runs/`）；测试脚本先把代码复制到作业内存盘（`$SLURM_TMPDIR`）再运行，因为部分测试会在仓库下写临时文件。
- 环境与以往运行记录一致：`module load StdEnv/2023 gcc/12.3 opencv/4.9.0 python/3.11 scipy-stack/2024a`，`.venv` 中为 Alliance wheel 的 torch 2.3.1（CUDA 12.2，cuDNN 9.2.1），numpy 1.26.4 来自 `scipy-stack/2024a`。在 Alliance 集群上用 `virtualenv --no-download .venv` 和 `pip install --no-index` 安装；`requirements_cuda.txt` 面向能访问 pytorch.org 的机器，与集群上的构建不同。

## 缺失零值训练对照

新增可选 `missing_value_policy: "masked"`：在标准化前按原始 IBI `>0` 建立观测掩码，训练集 scaler 排除缺失零值，输入缺失位置使用标准化空间的 0 占位，epsilon MSE 仅对观测点求平均。S4 网络与输入通道不变。默认 `preserve` 保持下面描述的旧全点训练行为；零占位输入仍可能通过时序网络影响邻近预测，不能声称屏蔽损失就恢复了真实缺失值。

配对实验会使用同一正值参考掩码评估两组 KL，并冻结相同的验证窗口。运行方式与限制见 [缺失值对照说明](docs/missing_value_ablation.md)。

```bash
python scripts/run_missing_value_ablation.py --config dataset_config.json --check-only
sbatch submit_missing_value_ablation.sh
```

## 安装

```bash
git clone https://github.com/TUTUisAbigCAT/dataset-generation-v2.git
cd dataset-generation-v2
```

使用 Python 3.11（与 Fir 上 `module load python/3.11` 及运行记录中的 Python 3.11.5 一致）。`requirements_cuda.txt` 固定 PyTorch 2.3.1 + CUDA 12.1 构建及其余依赖（运行记录中的实际版本为 torch 2.3.1），`requirement.txt` 只是引用它；来源参照 [PyTorch 官方历史版本说明](https://docs.pytorch.org/get-started/previous-versions/#v231)。需要可用的 NVIDIA GPU 与兼容驱动。若采用集群提供的 CUDA wheel，应记录实际版本并重新运行检查。

Linux / Fir（在克隆后的项目根目录）：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirement.txt
python scripts/run_dreamt.py --check-only
```

Windows PowerShell：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirement.txt
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 --check-only
```

`run.ps1` 优先使用 `DATASET_GENERATION_PYTHON` 指定的解释器，然后使用项目内 `.venv`，最后读取可选的私人 `runtime_config.json`。公共仓库不包含任何本机解释器路径；没有可用环境时会说明如何安装。Linux 直接使用已激活环境中的 `python scripts/run_dreamt.py`。

## Fir 提交

先按上面的 Linux 命令准备 `./.venv`，并在 `dataset_config.json` 中设置集群上的真实 IBI NPZ 路径。在项目根目录执行：

```bash
sbatch submit.sh
```

当前 `submit.sh` 使用用户指定的 `def-plago` 账户、4 CPU、1 GPU、10 小时时限，加载 StdEnv/2023、gcc/12.3、opencv/4.9.0 和 python/3.11，激活 `./.venv` 后运行主入口。依赖需提前安装，提交脚本中的 pip 行保持注释。

提交命令运行完整的 **训练 → 去噪评估 → 修正后验噪声系数的 200 步生成**，默认最多 50 个训练 epoch、batch size 8、4 个主机线程。各次运行单独保存源码、配置、checkpoint 和日志。

在**已经分配 GPU 的计算节点**上验证环境和完整流程：

```bash
python scripts/check_cuda.py
python scripts/smoke_cuda.py --threads 4
```

第一条命令同时在实际 CUDA 设备上检查 S4 的 complex64 / complex128 Cauchy 数值和梯度，以及 S4 核与独立稠密递推的结果。第二条命令自动创建四个人的人工短记录，运行 1 个 epoch、去噪评估和完整采样，并保存 `cuda_smoke_report.json`。它不修改真实数据，也不代表收敛或生成质量已合格。

## 数据目录与训练

`dataset_config.json` 当前保留用户指定的集群数据路径，并要求恰好 88 条记录及 S092。随附 `example_data` 只有四个人的**人工格式样例**；测试它时需使用不含 `evaluation_protocol` 的独立配置，不能仅替换当前配置的目录。`scripts/smoke_cuda.py` 会自动创建独立样例配置。真实数据需用户自行准备，仓库不包含真实受试者数据或训练 checkpoint。

训练真实数据时，只需将 `data_dir` 改成兼容的 IBI NPZ 文件夹；`metadata_path` 和 `split_path` 可以保持 null。配置中的相对路径以配置文件所在目录为基准。

```text
DREAMT/
  participant_info.csv
  DREAMT_PIBI_SE_new/
    S001.npz
    S002.npz
    ...
```

- `data_dir` 读取原项目已提取的 IBI，默认 25 Hz、秒单位，不直接读取原始 BVP/ECG CSV。
- NPZ 使用原字段 `data, stages, fs, ahi`。不要求模拟器字段、时间索引或额外 subject_id。IBI 可以是向量或单列数组。
- CSV 位于 NPZ 文件夹或其直接上一层，必须有 `SID, AHI, BMI, AGE, GENDER`；SID 对应 NPZ 文件名，GENDER 为 F/M。原四字段 NPZ 不足以提供全部个人条件。
- 原始 stage 编码为 W=0、N1=1、N2=2、N3=3、REM=4；读取后合并为 W=0、Light=1、REM=2、Deep=3。不要传入已经合并的标签再映射一次。
- 当前 `evaluation_protocol` 模式忽略 `splits.json`，所有 88 条记录参与训练，S092 另作训练内评估。只有不含 `evaluation_protocol` 的历史配置才读取 `splits.json`，或按固定种子 42 划分 75% / 12.5% / 其余。
- 100 Hz 输入可设置 `downsample_rate=4`；其他单位通过 `multiplier` 明确换算。

```bash
python scripts/run_dreamt.py --check-only
python scripts/run_dreamt.py --epochs 50 --batch-size 8 --threads 4
```

也可通过 `--data-dir /path/to/DREAMT_PIBI_SE_new` 覆盖 NPZ 目录，或把私人路径写进已忽略的 `dataset_config.local.json` 并传入 `--config dataset_config.local.json`。Windows 使用 `run.ps1` 时传入相同参数即可。

默认每次训练创建独立的 `runs/dreamt_<UTC时间戳>`，保存源码、配置、数据使用协议、训练数据统计、checkpoint 和日志。每个 epoch 结束执行生成验证，训练结束后再执行去噪评估及修正后的 200 步采样。`--skip-generation` 只跳过最后的独立采样任务，每轮 validation 仍执行。旧模型评估的数据、长度、日程和模型参数绑定原训练 manifest，不跟随后来修改的全局配置；使用当前评估入口时，采样器采用后验方差平方根修正。

## 扩散日程与历史 checkpoint

在 `dataset_config.json` 顶层设置：

```json
"diffusion_schedule": "linear_power",
"terminal_alpha_bar": 1e-8
```

`run_dreamt.py` 和 `run_simulation.py` 的新运行省略这两项时也会显式记录上述默认值。`linear_power` 从原始200步线性 beta（`0.0001 → 0.02`）计算 `alpha = 1 - beta`，再使用 `c = log(target) / sum(log(alpha))`、`alpha_new = alpha ** c` 和 `beta_new = 1 - alpha_new`。累计 alpha 的终点约为 `1e-8`，对应信号系数约 `1e-4`；原线性日程的终点约为 `0.13218`。这是接近纯噪声的有限端点，不是精确零信噪比，也不单独证明生成质量提高。

保留200步、原始整数 timestep 条件、S4网络、epsilon MSE、Adam及反向均值公式。只接受 float32 下严格处于 `(0,1)` 的 beta、alpha 和累计 alpha，以免零端点导致现有 epsilon 反向式或引导式除零。可以显式选择 `"diffusion_schedule": "linear"` 运行原日程；此模式忽略终点目标，但仍记录配置。

新运行的冻结 JSON、`training/run_manifest.json`、最佳 checkpoint 对应的 manifest 以及验证协议记录同一日程。`diffusion_identity` 包含日程名、参数、有效终点、完整 float32 beta 数组及 beta/alpha/累计 alpha 的 SHA256。两个评估入口只按训练 manifest 重建，并核对身份；不能给现有 checkpoint 单独切换采样日程。历史 manifest 缺少新字段时始终恢复原 `linear`，不使用当前 JSON 的新默认值。非线性日程缺少身份记录或记录不一致会报错。不同日程应从新模型开始独立实验，不能把旧模型换日程后的结果当成正常评估。

## 配置窗口包含的睡眠 epoch 数

在 `dataset_config.json` 顶层设置：

```json
"window_epochs": 4
```

| window_epochs | 时间长度 | 窗口点数 / 向量维度 |
|---|---|---|
| 1 | 30 秒 | 750 |
| 2 | 60 秒 | 1500 |
| 4（默认） | 120 秒 | 3000 |
| 8 | 240 秒 | 6000 |

该值必须是正整数，省略时兼容旧配置使用 4。每个睡眠 epoch 固定为 30 秒 × 25 Hz = 750 点。主入口自动令 `window_size = s4_lmax = 750 × window_epochs`，数据加载、条件标签数、验证窗口长度、去噪评估和生成使用同一长度；不需要改 `submit.sh` 或 Python 命令。短于该长度的记录无法提供窗口，若一个 split 没有合法窗口会明确报错。

`window_epochs` 与训练次数 `--epochs`、单条记录截断选项 `max_epochs` 含义不同，也不会改变 W/Light/REM/Deep 四个标签类别或 10 个输入通道。新运行将窗口配置写入源码快照、冻结数据身份和 manifest；评估 checkpoint 按其原训练长度运行，不受后来修改全局 JSON 的影响。旧身份未记录该字段时按 4 处理。

## 每轮 validation、逐窗口高斯 KL 和平均 loss

每个 epoch 完成全部 optimizer 更新后（包括最后一轮），用当前权重在验证集条件下从噪声生成配置长度的 IBI。执行与训练相同的完整扩散日程，默认 200 步；采样片段由固定上游源码提取，经哈希检查后仅施加下述后验噪声系数修正。验证窗口独立生成，推理 stride 为完整的 `L = 750 × window_epochs` 点，不将不同片段或受试者互相拼接；训练 stride 固定为 750 点（30 秒），K=4 时相邻窗口重叠 90 秒，K=1 时不重叠。

对于 `step > 0`，上游片段将 `posterior_variance = beta_t * (1 - alpha_bar_prev) / (1 - alpha_bar_t)` 直接乘标准高斯噪声；当前运行时改为 `sqrt(posterior_variance) * noise`，因此注入噪声的方差等于后验方差。`step == 0` 仍不加噪。反向均值、随机数调用及顺序、条件与引导系数均不改动；日程由外部适配器按训练记录提供，每轮验证与最终采样一致。每轮验证与 `scripts/evaluate_original_sampler.py` 使用相同的平方根修正；该脚本保留旧名称以兼容现有入口。

`extract_original_pipeline()` 保留原始片段供审计，`extract_corrected_pipeline()` 生成只含单处修正的运行片段。报告分别记录上游快照逐字未改（`upstream_snapshot_byte_identical: true`）与运行采样片段已修正（`sampler_source_byte_identical: false`、`posterior_variance_sqrt_corrected: true`）；详细来源记录 `posterior_noise_scale: "sqrt_posterior_variance"`。历史日志、checkpoint 和冻结源码不改写。修正前后采样结果应在相同 checkpoint、数据与种子下对照，不能将公式修正本身当成生成质量已经改善的证据。

### S4 后端选择与历史 checkpoint

本地 `TSImputers/S4Model.py` 的 `cauchy_slow` 在求和前分别拼接 `v`、`w` 的共轭，修正回退路径仅计算一半共轭对的问题。该 PyTorch 实现始终可用，CPU 输入始终使用它。CUDA 输入只有在 dtype、形状和梯度要求均兼容时才使用可选 CUDA 扩展；否则使用已安装的 PyKeOps，或在同一 CUDA 设备上执行 PyTorch 回退。分派器检查输入设备、复数精度和可广播维度；扩展输入先解除共轭视图并转为连续内存，PyKeOps 按实际设备选择后端，不隐式搬到 CPU 或降低精度。

网络层数、维度和权重键不变，但回退算子和后端选择发生变化；报告记录 `imported_core_byte_identical: false`、`s4_fallback_conjugate_corrected: true`、`s4_device_dtype_dispatch_corrected: true`。源码检查只允许三块精确替换：PyKeOps 输入和设备、始终可用的共轭回退及分派器、S4 调用位置。这些修正不能直接证明生成质量改善。

生产评估入口要求训练 manifest 中的 `source_sha256["TSImputers/S4Model.py"]` 与当前实现完全匹配；缺少记录或不一致时停止。历史 checkpoint 应在其原冻结工作区中复现，不能仅凭权重形状一致就载入修正后的 S4 算子。每轮验证复制同一次训练的模型参数并使用相同源码与后端。

独立后端检查可按实际设备运行：

```bash
python scripts/check_s4_backends.py --device cpu
python scripts/check_s4_backends.py --device cuda
python scripts/check_s4_backends.py --device both
```

默认 `--device cpu`；此数值诊断不改变生产入口的 CUDA 要求。显式请求 `cuda` 或 `both` 而没有可用 GPU 时检查失败，不以 CPU 代替或记为跳过成功。检查覆盖两种复数精度、梯度和独立稠密 S4 递推；可选扩展只有在实际安装且设备可用时才验证。CPU 检查通过不能作为 CUDA 路径已验证的证据。

在 `dataset_config.json` 中设置：

```json
"validation": {
  "max_windows": null,
  "batch_size": 8,
  "seed": 20261020,
  "kl_variance_floor_ms2": 1.0
}
```

当前配置使用 S092 的全部互不重叠合法窗口（`max_windows: null`）；不含 `evaluation_protocol` 的历史配置仍使用 val split。不足一个窗口的尾段和含无效睡眠标签的窗口不参与；候选搜索对齐 30 秒边界。只有显式设置整数 `max_windows` 才执行固定种子的子集评估。所选窗口及数量记录在 `training/validation/protocol.json`，评估不重新拟合标准化参数。训练期间窗口、顺序、采样种子不变；修改 batch_size 可能改变采样随机流，跨实验比较应保持整个 validation 配置一致。

唯一的生成验证指标是 `gaussian_kl_real_to_generated`：**每个真实窗口与对应生成窗口的一维高斯近似 KL，再对全部窗口取算术平均**，使用自然对数，单位为 nats，越小越好。全部窗口形成 `X_real, X_gen: [N, L]`；同索引的两个窗口配对，生成窗口使用该真实窗口的条件。只统计 IBI，反归一化到毫秒后以 float64 沿每个窗口内部的时间点轴 `dim=1` 分别计算均值和总体方差（`correction=0`）：

```text
mu_real[n] = mean_j(X_real[n, j])
v_real[n]  = mean_j((X_real[n, j] - mu_real[n])²)
mu_gen、v_gen 同理

vr[n] = max(v_real[n], kl_variance_floor_ms2)
vg[n] = max(v_gen[n], kl_variance_floor_ms2)

KL_window[n](real || generated)
  = 0.5 * (log(vg[n] / vr[n])
           + (vr[n] + (mu_real[n] - mu_gen[n])²) / vg[n] - 1)

gaussian_kl_real_to_generated = sum_n(KL_window[n]) / N
```

每个窗口分别形成一个真实高斯和一个生成高斯，计算的是 `KL(real || generated)`，不是把全部窗口混合后求一次 KL，也不对 L 个时间坐标的 KL 求和。每个窗口等权，**不是每个受试者等权**；提供更多合法验证窗口的受试者会获得更大权重。跨 batch 累加 KL 总和与窗口数，最后除以总窗口数，最后一个短 batch 不会被额外放大权重。

两侧方差采用相同的固定下界，默认 `1.0 ms²`（对应 1 ms 标准差）；配置必须为正有限数，下界及方向写入验证协议并随运行冻结。下界只用于拟合高斯的方差，不裁剪 IBI 波形，不改变训练标准化；当前 observed_only 配置仅在参考正值位置统计两侧矩；仅历史 training + preserve 模式包含原存储零值。常量窗口的方差为零，计算时使用下界。

该指标只比较每个窗口内的幅值均值和方差，**对窗口内部的时间排序不敏感**：任意打乱一个窗口的采样点，均值、方差和对应 KL 都不变。它忽略自相关、频谱、非高斯结构和接缝连续性，不是 L 维序列联合分布的 KL，也不是整夜生成质量或条件利用能力的充分证明。只有一个验证窗口时也能用窗口内 L 个点计算该指标，但一个配对样本不足以评价生成分布或泛化能力；同条件生成本身的随机性也会影响配对得分。

协议版本为 `ibi_epoch_window_gaussian_kl_v4`。旧 `ibi_epoch_diagonal_gaussian_kl_v3` 是沿 `dim=0` 跨窗口统计每个坐标，再对 L 个坐标的 KL 求和；现在改为沿 `dim=1` 统计每个独立窗口并平均逐窗 KL。**旧值与新值不能直接比较，旧的非零 KL 阈值也不能直接沿用。** 改变 `window_epochs` 同样会改变窗口内部统计和样本选择；比较实验仍需固定窗口长度、数据及验证配置。

生成、逐窗口统计和 KL 累加按 batch 在 CUDA 上执行，不保留跨 batch 的生成波形或逐窗统计结果。条件、参考数据和协议元数据存放在主机；退出验证时恢复随机数状态，不改变训练模型的模式、梯度、buffer 或后续训练随机流。KL 不增加采样次数，每轮仍需 `ceil(N/validation.batch_size) × 200` 次采样模型调用和一个独立模型副本。全量采样仍是主要计算工作，修改指标不会跳过它。

训练 `train_mean_loss = Σ(batch_MSE × batch样本数) / Σ(batch样本数)`，最后一个短 batch 按实际样本数加权，输出普通数值。`training_report.json` 中的 `mean_loss` 为实际训练过程的同口径平均；反向传播仍使用原始 MSE，没有将训练 loss 改为 KL。

`training/epoch_metrics.csv` 使用以下字段；当前 `selection_mode: current` 不写入表中的两个平滑专用字段：

| 字段 | 含义 |
|---|---|
| `epoch` | 已完成的训练轮次 |
| `train_mean_loss` | 当轮按样本数加权的平均训练 MSE |
| `gaussian_kl_real_to_generated` | 当轮全验证集的配对窗口高斯 KL 算术平均，nats |
| `smoothed_gaussian_kl_real_to_generated` | 仅历史平滑模式：最近完整滑动窗口的平均 KL |
| `validation_seconds` | 当轮验证耗时，包含采样、KL 和最佳权重保存 |
| `smoothing_ready` | 仅历史平滑模式：是否已达到滑动平均所需轮数 |
| `metric_improvement` | 当前模式为当轮 KL 是否刷新最低值；历史模式比较平滑 KL |
| `early_stopping_bad_epochs` | 连续没有达到改善条件的轮数 |
| `stopped_early` | 是否在本轮触发早停 |

旧整体／逐窗口均值方差误差、方差比、向量 L2、`joint_improvement` 及其相关计算已从每轮验证中移除。每轮 `training/validation/epoch_0001/metrics.json` 等文件保留平均 KL、采样信息、早停状态；逐窗口 KL 计算后汇总，不另输出逐窗列表。所选窗口元数据只在协议中保存。独立去噪评估、最终生成报告保持各自的输出用途。历史运行的 CSV 和冻结源码不改写，新配置对新启动的运行生效；读取相同名字的 KL 列时应同时检查协议版本。

## 当前 KL 选模与历史平滑早停

当前 `dataset_config.json` 设置 `selection_mode: current`、`smoothing_window: 1` 和 `enabled: false`，直接按每轮 KL 保存 best，关闭提前终止。以下是保留的历史平滑模式配置（省略 `selection_mode` 时使用）：

```json
"early_stopping": {
  "enabled": true,
  "patience": 10,
  "smoothing_window": 5,
  "min_delta_kl": 0.0
}
```

监控 `gaussian_kl_real_to_generated` 最近 5 个训练 epoch 的简单滑动平均（SMA）。前 4 轮预热，等待次数为 0，不生成最佳 KL checkpoint；第 5 轮建立平滑参考值并首次保存。以后仅当 `当前平滑 KL < 参考值 - min_delta_kl` 才更新参考值、清零等待计数并保存当前权重；否则等待次数加 1。连续 10 轮没有改善时，在当轮验证结束后停止，默认最早第 15 轮。相等不算改善，小幅下降可以累计超过固定参考值上的阈值。

`min_delta_kl` 必须为有限非负数，单位为 nats，默认 0 表示任何严格下降。旧配置中的 `min_delta_mean_ms` 和 `min_delta_variance_ms2` 仅在值为 0 时兼容并从冻结配置中移除；非零旧阈值会报错，需改用 KL 阈值。这里判断的是历史相对改善，没有绝对质量达标线。

主入口和 `submit.sh` 默认最多 `--epochs 50`，可以从命令行覆盖。`enabled: false` 只关闭提前停止，仍更新平滑指标、等待次数及最佳 KL 权重；未满滑动窗口的短训仅保存最终权重。

- `training/best_kl_model.pth` 与早停计数清零同步更新，保存触发平滑 KL 改善的当轮模型。只平滑指标，不平均权重、不做模型 EMA。
- 训练结束时，`training/best_kl_manifest.json` 记录所选 epoch、原始和平滑 KL、滑动区间、权重哈希以及验证协议，供原评估入口使用。新运行不再创建 `best_mean`、`best_variance`、`best_joint` checkpoint。
- 最终 `saved_models/DREAMT/model.pth`（主工作流位于运行目录 `workspace/` 下）仍保存实际停止时的权重。主流程后续评估默认使用最终模型，不自动切换为最佳 KL 模型。
- `training/training_report.json` 的 `epochs` 是实际完成轮数，`requested_epochs` 是上限；`stop_reason` 区分 `early_stopping` 和 `max_epochs`。

训练结束后使用最佳 KL 权重执行修正后的采样：

```bash
python scripts/evaluate_original_sampler.py \
  --training-args-json /path/to/run/training/best_kl_manifest.json \
  --output-dir /path/to/run/generation_best_kl
```

## 实验输出目录

在同一个 `dataset_config.json` 中设置 `output_root`，指定实验输出的父目录；项目默认值为 `"runs"`。例如（仅展示相关字段，保留其余数据配置）：

```json
{
  "data_dir": "/path/to/DREAMT_PIBI_SE_new",
  "output_root": "/scratch/your_username/dataset-generation-runs"
}
```

每次运行在该目录下创建 `dreamt_<UTC时间戳>/`，保存 `status.json`、数据预检以及训练、评估和生成结果。`--check-only` 也使用此位置。`output_root` 的相对路径以所选 JSON 文件所在目录为基准，支持 `~`；应填写非空字符串。旧配置未填写该字段时，仍使用项目内的 `runs/`。

直接执行 `sbatch submit.sh` 即会读取该配置。命令行 `--output-dir /path/to/new_run` 优先级更高，它指定最终的单次运行目录，不再追加时间戳；相对路径仍以启动命令的工作目录为基准，已有目录会报错以避免覆盖。Slurm 自身的 `slurm-<jobid>.out` 日志及单独运行的 smoke 脚本仍遵循各自的输出设置。

## CUDA 执行范围

生产计算入口强制检查 CUDA；没有可用 GPU、安装了 CPU 版 Torch 或设备初始化失败，会直接报错，不会回退 CPU。模型参数、buffer、条件 mask、时间步、前向/反向、损失、去噪状态及评估张量运算在同一 CUDA 设备上。原采样器的 torch.normal 工厂存在例外：已检查的 PyTorch 版本中，它不会被 torch.device 上下文迁移，仍先在 CPU 生成噪声，再转入 CUDA。诊断会记录实际设备，保留这一路径以控制随机数对照。运行报告记录实际设备、GPU 名称和 Torch / CUDA / cuDNN 版本。

主机负责文件读写、WatchSleepNet 数据预处理、标签和索引元数据、原 seed42 模型初始化、NumPy 扩散表初始化及最终序列化；模型和扩散表在计算前整体转入 GPU。原 Adam 控制计数器允许留在主机，以保留原优化器配置。

`--check-only` 和旧短跑脚本的 `--prepare-only` 只验证数据，不运行模型，因此无需 GPU。CUDA 随机流不承诺与历史 CPU 随机流逐位一致。

## 与 WatchSleepNet 的一致范围

原始读取的 flatten → 倍率 → 整数 stride → 完整 30 秒切段 → 四类标签映射，以及信号零标记、tuple / collate 约定，都与提供的 `SSDataset` 对齐。原文件与冻结快照 SHA256 一致。原训练 engine 在调用模型前没有额外输入归一化或增强；网络内部 BN 属于原分类模型。

生成任务保留以下明确适配，因此整条分类和生成训练链路并不相同：

| 项目 | 原 WatchSleepNet | 本生成任务 |
|---|---|---|
| 模型输入 | 整夜 epoch 序列，可 padding | 同一人的 K 个连续 epoch，750 × K 点，不跨人或 padding |
| 长度上限 | 1100 个 epoch | 默认保留整夜；max_epochs=1100 可复现上限 |
| 标签条件 | 四类分类目标 | 四类 one-hot 条件，另加 AHI/BMI/AGE/GENDER |
| 数值标准化 | loader/engine 不做输入 z-score | 仅训练集拟合 IBI 与连续个人条件的 z-score |
| 分组与窗口 | 原任务的受试者 split/k-fold | 固定按人划分，120 秒窗口、30 秒步长（75% 重叠） |
| 无效片段 | 原 loader 保留并取段首标签 | 过滤非有限/负值、无效或段内不一致标签及已知时间缺口 |

原提取脚本的片段首尾、异常位置及峰提取失败产生的零值原样保留，不插值或裁剪；统计和原 MSE 包含这些存储零标记。没有时间索引的四字段 NPZ 只能依据存储顺序，无法恢复预处理已删除的原始时间间隔。

## 验证与限制

可复现检查命令：

```bash
python -B -m unittest discover -s tests -v
python -B scripts/verify_upstream_boundary.py --output runs/source_boundary.json
python -B scripts/audit_watchsleep_chain.py --output-dir runs/chain_audit
```

原数据链路回归检查覆盖 25 Hz 与 100 Hz 输入的 epoch 信号和标签、四段拼接的九个条件通道及反归一化。新增测试覆盖旧线性日程逐bit兼容、新日程端点与身份核对、逐窗口均值/总体方差及配对 KL、短 batch 按窗口数汇总、最后一轮验证、固定窗口、随机状态恢复、模型副本，以及后验方差平方根和重叠窗口独立存储修正后的完整 200 步采样。缺少 CUDA 时，真实 GPU 测试会显式跳过，不能视为通过。

12 份 WaveStitch 上游快照逐字未改；5 个导入核心文件中，4 个逐字未改，`TSImputers/S4Model.py` 仅允许上述共轭回退与设备/精度分派的三块精确替换。移除允许的数据适配、外部日程导入/配置、设备适配、epoch 验证/日志和早停分支后，训练循环与上游相同。源码检查器还独立比较原始与运行时采样片段，仅允许给完整后验方差项加一次 `torch.sqrt`，以及在噪声函数返回前使用 `.clone()` 分离重叠窗口的可写存储；噪声的重叠数值和随机数调用保持一致。同设备、不发生复制时，`unfold` 视图的重叠存储会互相覆盖；CPU 小模型实验验证了这一问题。但现有 CUDA 路径中的 `torch.normal` 先在 CPU 生成噪声，再通过 `.to(cuda)` 复制，已分离可写存储，因此额外 `.clone()` 可以保持输出逐位相同。不能据此断言旧集群输出受该共享存储问题影响。日程数组由明确记录的外部适配器提供。该检查不执行采样。检查器可重新生成详细报告；本机历史运行日志和机器路径未纳入公共仓库。

目前尚未完成 Fir GPU 实测，也未用真实 DREAMT 数据验证生成质量。人工短记录和接口测试不能证明收敛，跳过的 GPU 测试不能视为通过。请在已分配的 GPU 计算节点上执行上述 `check_cuda.py` 和 `smoke_cuda.py` 后再进行正式训练。

## 使用 S092 条件生成整夜 IBI

`scripts/generate_night.py` 直接读取模型 `state_dict` 格式的 `.pth` 权重，以 S092 整夜睡眠标签及 AHI/BMI/AGE/GENDER 为条件生成 IBI。无需 `run_manifest.json` 或 `best_kl_manifest.json`，也不会自动读取它们。受试者 ID 不区分大小写，真实 IBI 不作为生成种子。

在 GPU 计算节点、项目根目录运行：

```bash
python scripts/generate_night.py \
  --checkpoint /absolute/path/to/best_kl_model.pth \
  --config dataset_config.json \
  --subject S092 \
  --seed 42 \
  --threads 4 \
  --stride-epochs 1 \
  --windows-per-group 4 \
  --output-dir runs/S092_generated
```

只需指定权重路径；`--config` 默认使用项目中的 `dataset_config.json`。窗口长度取 `window_epochs * 750`，扩散日程取 `diffusion_schedule` 和 `terminal_alpha_bar`，其余网络及 200 步参数沿用当前 S4 baseline。数据路径、multiplier、downsample_rate、max_epochs、split_path/split_seed 也从该 JSON 读取，相对路径以 JSON 所在目录为基准。已有的 `DREAMT_*` 环境变量不会覆盖显式配置。

**配置及训练数据需要与训练时一致。** `.pth` 不包含原始数据 scaler 或扩散日程，本入口按配置中的训练集重新拟合 IBI/AHI/BMI/AGE 的归一化参数，不利用 S092 的参考 IBI 单独拟合，也不能仅凭权重核实历史配置。若训练时改变过 `window_epochs`、数据目录/划分、`max_epochs` 或日程，应使用当时的配置。运行目录中保留的 `workspace/dataset_config.json` 也可以通过 `--config` 指定。

模型完整恢复 checkpoint 中的参数和持久缓冲区；先校验 keys、shape、dtype、有限值，再执行 `load_state_dict(strict=True)` 并逐张量核对。S4 构造时带共享存储的缓冲区先复制成独立连续存储，以便精确恢复，复数分量保留。权重在一次读取后载入，summary 记录实际读取字节的 SHA256。该入口不会要求构造缓冲区与训练初始化逐位相同；训练代码和原有验证入口保持原行为。

预检查可以在登录节点执行，不构造模型、无需 GPU；因此它只确认文件路径、数据、条件和生成计划，不验证权重的网络结构兼容性：

```bash
python scripts/generate_night.py \
  --checkpoint /absolute/path/to/best_kl_model.pth \
  --config dataset_config.json \
  --subject S092 \
  --check-only \
  --output-dir runs/S092_plan
```

每次使用新输出目录。实际推理强制 CUDA。默认每隔 30 秒取窗，每组最多 4 个窗口；组内保留重叠指导，后组在每个去噪时间步固定已生成的前缀，再仅追加新样本。窗口长度由配置决定，`--windows-per-group` 是每组窗口数量。精确保留前缀不代表接缝或生理质量已得到保证。

“整夜”指文件内全部完整的 30 秒 epoch，忽略训练时 `max_epochs` 对目标夜晚长度的限制；不足 30 秒的尾部数量写入 summary。未知/段内不一致标签和已知时间缺口会报错。没有时间轴的文件按存储顺序生成。明确指定的受试者可以来自 test split；归一化仍仅按配置的训练集计算。

成功后输出 `S092.npz`、该受试者的 `participant_info.csv` 和 `summary.json`。NPZ 的 `data` 为 25 Hz、秒单位的生成 IBI，`stages` 保留源五类标签并逐点对齐，另有 `fs`、`ahi`、`synthetic=True` 及可用时间轴。模型条件将 N1/N2 合并为 Light；保留原标签不表示模型独立区分这两类。读取生成文件时使用 `multiplier=1`、`downsample_rate=1`。

采样器返回后若导出检查发现非有限值、负值或 float32 溢出，会保存未裁剪的 `diagnostic_generated.npz` 与失败 summary。若采样过程中已失败，则只保证失败 summary，不宣称存在完整诊断序列。本机测试使用人工记录和小型模型，真实 S092 整夜质量及 CUDA 运行仍需在集群上验证。

### 使用 Slurm 提交推理

所有推理参数直接写在 `submit_inference.sh` 中，提交时无需传参。Slurm 打开日志文件早于脚本执行，因此先创建日志目录：

```bash
cd /project/def-plago/yxtao/dataset-generation
mkdir -p /home/yxtao/links/scratch/dataset-generation/logs
sbatch submit_inference.sh
```

脚本沿用 `def-plago`、1 张 GPU、4 核 CPU、10 小时及现有 modules/`.venv`，固定工作目录为 `/project/def-plago/yxtao/dataset-generation`。权重直接使用 `/home/yxtao/links/scratch/dataset-generation/runs/dreamt_20261026T234653_562786Z/training/best_kl_model.pth`，配置使用项目中的 `dataset_config.json`。更换权重或配置时直接修改脚本中的路径。

结果保存到 `/home/yxtao/links/scratch/dataset-generation/runs/S092_generated_<job_id>`，日志为 `/home/yxtao/links/scratch/dataset-generation/logs/inference_s092_<job_id>.txt`。CLI 会按生成组打印进度。

## 缺失值对照：固定验证波形与等步数长训

`submit_missing_value_ablation_extended.sh` 先对已完成两组第 10 轮最终权重补导出相同 64 个验证窗口的波形、逐窗口均值/方差及 KL 分项并画图，再从头各训练 30 轮，严格核对两组更新次数一致。旧 `.pth` 不含优化器/RNG，因此这不是断点续训。每轮的 `waveforms.npz` 和 `per_window_metrics.csv` 均使用同一参考掩码；原始零值和生成负值保留。详细输出结构与执行方式见 [缺失值对照说明](docs/missing_value_ablation.md#固定验证波形诊断与-30-轮等步数对照)。

## 两个独立预处理实验：零值替换与固定范围归一化

`submit_zero_fill_one.sh` 只将原始 IBI 的 0 替换为 **1 秒**，继续使用训练集 z-score；`submit_minmax.sh` 保留原始 0，将 IBI 的 **[0,2] 秒映射到 [-1,1]**，生成后反归一化。两者以旧 `preserve + z-score` 为共同基线，分别从头训练 30 轮，不组合两种改动。范围归一化只作用于 IBI 列；越界输入报错，噪声与生成输出不裁剪。

两个脚本均复用已完成 30 轮对照中的配置与固定验证窗口，核对原始数据、训练预算和未变的网络/采样代码，验证继续只对原始正值位置评分。详见 [独立预处理实验说明](docs/preprocessing_experiments.md)。

## min-max 后续对照：[0,1] 与输入 dropout

`submit_minmax01.sh` 将干净 IBI 的 `[0,2]` 秒映射到 `[0,1]`，推理后乘 2 恢复秒。`submit_minmax_dropout.sh` 保持 `[-1,1]`，训练时将加噪后的 IBI 输入按 10% 概率逐点置为归一化空间 0；条件、epsilon 目标和全点 MSE 保持原规则，验证与推理关闭该操作。

两组各自从头训练 30 轮，与已完成的 `minmax_20261103T003905Z_1223635` 使用相同训练预算和验证窗口。配置、计数、输出和提交方式见 [min-max 后续实验说明](docs/minmax_followup_experiments.md)。

## 当前实验：全部 88 条训练，S092 当轮 KL 选模

`submit_all88_s092_sweep.sh` 提交 12 个独立 CUDA 训练任务：两种 min-max 范围 × 输入/S4 两种 dropout 位置 × `0 / 0.03 / 0.05`。全部 88 条记录（含 S092）参与训练，不留出验证或测试主体；每轮只对 S092 的全部有效不重叠窗口生成评估，以当轮 KL 的历史最低值保存 best，不使用滑动平均。每组 30 轮、batch size 8，允许 12 组同时调度；实际启动取决于集群资源和账户限额。两个位置下的 `p=0` 是刻意保留的重复基线。当前 `dataset_config.json` 已设置此协议；完整配置、指标口径和提交方式见 [88 条训练 / S092 选模说明](docs/all88_s092_sweep.md)。

## 历史实验：16 组 dropout 与归一化对照

`submit_dropout_sweep.sh` 提交 16 个独立 CUDA 训练任务：`[-1,1]`、`[0,1]` 两种范围，各自分别测试输入 dropout 和原生 `s4_dropout` 的 `0.01 / 0.03 / 0.05 / 0.1`。每组只开启一种 dropout，另一种为 0。各组从头训练 30 轮、batch size 8，使用相同数据和固定验证窗口，最多同时运行 4 组。配置表为 `configs/dropout_sweep.json`；提交命令、机制和输出见 [16 组实验说明](docs/dropout_sweep.md)。

## S092 四阶段评估：两组最终第 30 轮权重

`submit_stage_evaluation.sh` 使用这次缺失值对照的两组 **final epoch-30** 权重，在相同 S092 原始阶段与人员条件下各生成 8 次。按原始 30 秒标签分别统计 W、Light、REM、Deep 的均值误差、方差误差、高斯 KL 和非正值比例；真实 IBI 不输入模型，混合阶段窗口不改成纯阶段条件。结果保留每次波形和分阶段图。执行前 `git pull`，创建日志目录，再 `sbatch submit_stage_evaluation.sh`。路径、身份核对、评分口径与输出说明见 [四阶段评估说明](docs/stage_evaluation.md)。

## S092 生成诊断：按顺序排查

`scripts/diagnose_generation.py` 固定 checkpoint，依次检查配置、同条件多次采样、条件响应和整晚续接。训练网络、日程和生产采样器不做改动。

1. **训练与推理身份核对**：比较模型结构、实际扩散表、训练集 NPZ/metadata 内容、split、scaler、输入通道及核心源码；用 `validation/summary.json` 或训练记录中的 best-KL 摘要核对实际权重字节。证据缺失为 `incomplete`，不一致为 `mismatch`，两者均停止后续采样。路径搬迁、训练 batch size 等非推理设置单独记录；最终模型 hash 不作为 best 权重的替代证明。
2. **同条件独立窗口**：依据标签为每个存在的阶段选一个代表窗口；每个窗口固定条件，以 8 个 seed 独立生成，记录每次均值、方差、KL，以及多次采样均值的波动。也可用 `--window-start-epochs` 指定窗口起点（从 0 开始）。
3. **固定噪声替换条件**：固定整个采样过程的 CPU/CUDA 随机流，分别替换四类 stage、AHI/BMI/AGE 的 ±1 个训练集标准差、以及性别。先重复 baseline 检验确定性，再记录生成响应和固定 x_t 下的噪声预测响应。超出基本合法范围的条件跳过并报告，不裁剪。响应存在只说明模型使用了条件，不能证明响应正确；反事实条件也没有对应的真实信号作为质量真值。
4. **独立窗口与整晚续接**：同一整晚条件分别执行独立窗口生成、当前重叠续接，各做 3 个 seed。使用完全相同的评估窗口计算均值、方差和逐窗口高斯 KL，保留全部原始输出。两分支的随机调用形状不同，因此不能把同 seed 称为完全配对的噪声轨迹，也不以逐点重建真实信号作为成功标准。

诊断专用入口读取已有 `training/run_manifest.json`，只用于第一步核对；普通 `generate_night.py` 仍只需要 `.pth` 与数据配置，不要求 manifest。这里也不需要不存在的 `best_kl_manifest.json`。诊断默认不自动修正不一致配置、不重新训练、不改变噪声生成设备、不裁剪负 IBI。

完整路径已写入 `submit_diagnostics.sh`，包括训练 `dreamt_20261026T234653_562786Z` 的 best 权重、现有训练记录及生成任务 `S092_generated_1179820` 的 summary：

```bash
cd /project/def-plago/yxtao/dataset-generation
mkdir -p /home/yxtao/links/scratch/dataset-generation/logs
sbatch submit_diagnostics.sh
```

结果目录为 `/home/yxtao/links/scratch/dataset-generation/runs/S092_diagnostics_<job_id>`。主要文件：

- `config_audit.json`：每项配置证据、状态与差异；未通过时优先查看此文件。
- `summary.json`：各阶段结论数据、随机数/设备记录、权重与源码摘要、原始输出位置；完成只表示诊断执行结束，不代表生成质量通过。
- `same_conditions_rows.csv`、`same_conditions_between_draw_rows.csv`：固定条件多次生成及随机波动。
- `changed_conditions_rows.csv`、`changed_conditions_epsilon_rows.csv`：条件干预的生成响应和去噪器响应。反事实行与原参考的 KL 只作数值记录，不作为该反事实的准确性评分。
- `independent_vs_continued_rows.csv`、`independent_vs_continued_comparison_rows.csv`、`independent_vs_continued_window_rows.csv`：整夜、分支差异及时间窗口统计。
- `diagnostics.npz`：秒单位的原始生成序列、条件和参考；跳过的条件槽位为 NaN，须结合 `condition_variant_valid` 使用。负值原样保留，不能直接当作通过生理校验的数据集导出。

可先在登录节点执行身份核对，不构造模型或使用 GPU：

```bash
python scripts/diagnose_generation.py \
  --checkpoint /absolute/path/to/training/best_kl_model.pth \
  --config dataset_config.json --subject S092 \
  --check-only --output-dir runs/S092_diagnostic_check
```

该命令默认从权重同目录读取 `run_manifest.json`、`validation/summary.json`；`--training-manifest`、`--validation-summary` 可显式指定，`--inference-summary` 可额外核对历史生成任务。每次使用新输出目录。实际采样强制 CUDA，本地 CPU 人工小模型测试仅验证诊断实现，不能代替真实 checkpoint 的集群实验。
