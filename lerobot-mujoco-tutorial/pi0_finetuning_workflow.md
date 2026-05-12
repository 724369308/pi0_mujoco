# PI0 微调训练完整工作流程

从数据采集到微调 PI0 训练并部署演示的完整流程。

---

## Step 0: 环境准备

```bash
# 安装依赖
pip install -r requirements.txt

# 解压物体资产
cd asset/objaverse
unzip plate_11.zip
```

**要点：**
- 确保 MuJoCo 版本为 **3.1.6**
- Python 3.10 环境
- 需要 GPU（在 A100 上验证）

---

## Step 1: 采集演示数据

**文件：** [`5.language_env.ipynb`](./5.language_env.ipynb)

使用键盘遥操作控制机械臂完成"把杯子放到盘子上"的任务，采集演示数据。

### 环境说明

- 使用 **SimpleEnv2**（语言条件环境），场景中包含多个杯子/盘子
- 每次运行会随机分配语言指令（如 `put mug 5 on the plate`、`put mug 6 on the plate`）
- 通过键盘控制机械臂末端执行器运动

### 操作键位

| 键位 | 功能 |
|------|------|
| WASD | XY 平面移动 |
| R / F | Z 轴上下移动 |
| Q / E | 倾斜 |
| 方向键 | 旋转 |
| 空格键 | 切换夹爪开合 |
| Z | 重置当前 episode |

### 关键配置参数

```python
REPO_NAME = 'omy_pnp_language'   # 数据集名称
NUM_DEMO = 20                    # 建议采集 20 个以上演示
ROOT = "./demo_data_language"     # 数据存储路径
SEED = 0                         # 固定物体位置；设为 None 则随机化
```

### 数据特征

```python
fps = 20,
features={
    "observation.image":    (256, 256, 3),   # 主摄像头图像
    "observation.wrist_image": (256, 256, 3), # 腕部摄像头图像
    "observation.state":    (6,),             # 末端执行器位姿 (x, y, z, roll, pitch, yaw)
    "action":               (7,),             # 6 关节角 + 1 夹爪
    "obj_init":             (9,),             # 物体初始位姿
}
```

**注意：** PI0 微调使用语言条件环境（`y_env2.py`），与 ACT 的普通环境不同。

### 数据目录结构

```
./demo_data_language/
├── data/
│   └── chunk-000/
│       ├── episode_000000.parquet
│       └── ...
└── meta/
    ├── episodes.jsonl
    ├── info.json
    ├── stats.json
    └── tasks.jsonl
```

---

## Step 2: 可视化数据（可选，推荐）

**文件：** [`6.visualize_data.ipynb`](./6.visualize_data.ipynb)

在仿真环境中回放采集到的动作数据，验证数据质量。

```python
dataset = LeRobotDataset('omy_pnp_language', root='./demo_data_language')
```

- 检查轨迹是否平滑、任务是否完成
- 确认图像与动作对齐
- 可选择上传到 HuggingFace Hub

---

## Step 3: 配置微调参数

**文件：** [`pi0_omy.yaml`](./pi0_omy.yaml)

```yaml
dataset:
  repo_id: omy_pnp_language     # 数据集名称
  root: ./demo_data_language    # 数据路径

policy:
  type: pi0
  chunk_size: 5                 # 动作分块大小
  n_action_steps: 5             # 每次预测的动作步数

output_dir: ./ckpt/pi0_omy      # 模型保存路径
batch_size: 16
job_name: pi0_omy
resume: false
seed: 42
num_workers: 8
steps: 20_000                   # 训练步数
eval_freq: -1                   # 关闭评估（节省时间）
log_freq: 50
save_checkpoint: true
save_freq: 10_000
use_policy_training_preset: true  # 使用预置微调配置

wandb:
  enable: true
  project: pi0_omy
  entity: <your_wandb_entity>
  disable_artifact: true
```

---

## Step 4: 微调训练

**脚本：** [`train_model.py`](./train_model.py)

```bash
python train_model.py --config_path pi0_omy.yaml
```

### 训练核心逻辑

| 阶段 | 说明 |
|------|------|
| 加载基座模型 | `cfg.policy.pretrained_path = 'lerobot/pi0'` — 从 HuggingFace 加载预训练 PI0 |
| 创建策略 | `make_policy(cfg, ds_meta=dataset.meta)` — 根据数据集特征自动配置输入/输出 |
| 数据加载 | `LeRobotDataLoader`，支持 `EpisodeAwareSampler` |
| 训练循环 | 前向 → loss → 反向传播 → 梯度裁剪 → 优化器更新 |
| Checkpoint | 每 `save_freq` 步保存到 `./ckpt/pi0_omy` |
| 日志 | 使用 Weights & Biases 记录 loss、梯度范数、学习率 |

### 训练参数

- **训练步数：** 20,000 steps
- **Batch size：** 16
- **学习率调度：** 由 `make_optimizer_and_scheduler` 自动配置
- **混合精度：** 默认启用 AMP

### 训练输出

```
./ckpt/pi0_omy/
└── checkpoints/
    ├── last/                          # 最新 checkpoint
    │   └── pretrained_model/          # 可直接加载的模型权重
    ├── step_00010000/
    └── step_00020000/
```

---

## Step 5: 部署演示

**文件：** [`7.pi0.ipynb`](./7.pi0.ipynb)

### 加载微调模型

```python
from lerobot.common.policies.pi0.modeling_pi0 import PI0Policy
from lerobot.common.policies.pi0.configuration_pi0 import PI0Config

# 从本地 checkpoint 加载
policy = PI0Policy.from_pretrained(
    './ckpt/pi0_omy/checkpoints/last/pretrained_model',
    dataset_stats=dataset_metadata.stats
)
policy.to(device)

# 也可从 HuggingFace Hub 直接加载微调好的模型
# policy = PI0Policy.from_pretrained("Jeongeun/omy_pnp_pi0", ...)
```

### 推理循环

```python
while PnPEnv.env.is_viewer_alive():
    PnPEnv.step_env()
    if PnPEnv.env.loop_every(HZ=20):
        # 1. 获取环境状态
        state = PnPEnv.get_joint_state()[:6]
        image, wrist_image = PnPEnv.grab_image()

        # 2. 组装模型输入
        data = {
            'observation.state': torch.tensor([state]).to(device),
            'observation.image': image.unsqueeze(0).to(device),
            'observation.wrist_image': wrist_image.unsqueeze(0).to(device),
            'task': [PnPEnv.instruction],
        }

        # 3. 模型推理
        action = policy.select_action(data)
        action = action[0, :7].cpu().detach().numpy()

        # 4. 执行动作
        PnPEnv.step(action)

        # 5. 检测任务成功
        if PnPEnv.check_success():
            policy.reset()
            PnPEnv.reset()
```

---

## 完整执行流程一览

```
[Step 0] 环境安装
    pip install -r requirements.txt
         ↓
[Step 1] 采集演示数据
    5.language_env.ipynb
    → 键盘遥操作，输出 ./demo_data_language/
         ↓
[Step 2] 可视化验证（可选）
    6.visualize_data.ipynb
    → 回放检查数据质量
         ↓
[Step 3] 配置微调
    编辑 pi0_omy.yaml
    → 设置数据路径、训练参数
         ↓
[Step 4] 微调训练
    python train_model.py --config_path pi0_omy.yaml
    → 加载 lerobot/pi0 预训练权重
    → 在自定义数据上训练 20,000 steps
    → 输出 ./ckpt/pi0_omy/
         ↓
[Step 5] 部署演示
    7.pi0.ipynb
    → 加载微调模型
    → 在仿真环境中实时推理
    → 完成任务后自动重置
```

---

## 注意事项

1. **环境选择：** PI0 微调必须使用语言条件环境（`SimpleEnv2` / `y_env2.py` / `example_scene_y2.xml`），与 ACT 的普通环境不同
2. **数据量：** 建议至少采集 20 个以上演示以获得可用的微调效果
3. **硬件要求：** 训练需要 GPU（项目在 A100 上测试），推理可在普通 GPU 上运行
4. **预训练模型：** `lerobot/pi0` 是 HuggingFace 上的 PI0 基座模型，训练时会自动下载
5. **备选方案：** 如果没有 GPU 训练条件，可直接使用已微调好的模型 `Jeongeun/omy_pnp_pi0`
