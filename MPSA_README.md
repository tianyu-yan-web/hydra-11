# MPSA Defense System - 多模块、高鲁棒性分层防御体系

## 概述

MPSA (Multi-module, High-robustness Layered Defense System) 是一个创新的联邦学习防御系统，专门设计用于抵御各种后门攻击。该系统摒弃了对神经网络特定"关键层"的启发式猜测，而是对每一层都进行无差别的、多维度的严格审查。

## 核心特性

### 🔍 **分层防御架构**
- **无差别审查**: 对每一层都进行严格检查，不依赖启发式假设
- **多维度分析**: 从幅值、稀疏性、方向性三个维度全面评估
- **历史记忆**: 维护客户端长期信誉，提供持续防护

### 🛡️ **五步防御流程**

#### 第1步：输入与分层处理
```python
# 将扁平化的模型更新重新组织成层级结构
ΔW_i = (ΔW_i^1, ..., ΔW_i^L)
```
- 按神经网络原始结构分解更新向量
- 支持任意网络架构的自动解析
- 为后续分析提供结构化数据

#### 第2步：并行特征提取（三大子模块）

##### 子模块1：幅值特征 (Norm)
```python
norm_i^l = ||ΔW_i^l||_2
```
- **用途**: 检测"蛮力"攻击
- **原理**: 恶意更新通常具有异常大的幅值

##### 子模块2：稀疏-符号联合异常 (S²A)
```python
sign^{+,l}_i = sign-S²A_i^l × sparse_i^l
```
- **用途**: 甄别隐蔽的精准攻击
- **创新点**: 结合符号一致性和稀疏性的协同惩罚机制
- **优势**: 精准识别在关键参数上的恶意修改

##### 子模块3：角度离群因子 (AOF)
```python
AOF_i^l = (1/k) Σ arccos(ΔW_i^l · ΔW_j^l / (||ΔW_i^l|| ||ΔW_j^l||))
```
- **用途**: 检测协同攻击
- **革新**: 从"距离中心"转向"邻里一致性"
- **能力**: 识别"抱团作恶"的攻击者集群

#### 第3步：层级异常分数计算
```python
Λ_i^l = Σ |ζ_{i,c}^l|  # 鲁棒Z分数的绝对值之和
```
- 使用中位数和MAD进行鲁棒标准化
- 避免被极端值"带偏"
- 统一不同维度的异常指标

#### 第4步：历史信誉裁决 (HTD)
```python
R_i^{(t)} = (1-α)r̂_i^{(t)} + αR_i^{(t-1)}
```
- **记忆机制**: 指数移动平均维护历史信誉
- **Huber截断**: 对极端异常者直接淘汰
- **容错能力**: 宽容偶尔的异常行为

#### 第5步：加权聚合与输出
```python
ΔW_{agg} = Σ w_i ΔW_i  # 基于信誉的加权聚合
```
- 信誉驱动的权重分配
- 自动过滤恶意客户端
- 保障模型收敛质量

## 实现详情

### 文件结构
```
src/
├── mpsa_defense.py      # MPSA防御系统核心实现
├── aggregation.py       # 集成到聚合框架
├── federated.py         # 联邦学习主程序
└── ...

test_mpsa.py            # 测试脚本
example_mpsa_usage.py   # 使用示例
```

### 核心类：MPSADefense

```python
class MPSADefense:
    def __init__(self, args, n_params, agent_data_sizes):
        # 初始化防御系统
        
    def aggregate_updates(self, global_model, agent_updates_dict):
        # 主要聚合函数，实现完整的五步防御流程
        return aggregated_update
```

## 使用方法

### 基本使用
```bash
cd src
python3 federated.py --aggr mpsa --data cifar10 --attack badnet --num_corrupt 4
```

### 参数说明
- `--aggr mpsa`: 选择MPSA防御方法
- `--data`: 数据集选择 (cifar10, cifar100, tinyimagenet)
- `--attack`: 攻击类型 (badnet, DBA, neurotoxin, pgd)
- `--num_corrupt`: 恶意客户端数量
- `--poison_frac`: 数据投毒比例

### 高级配置
```bash
# Non-IID环境测试
python3 federated.py --aggr mpsa --data cifar10 --attack badnet \
    --num_corrupt 4 --non_iid --beta 0.5

# 自定义轮数和客户端数量
python3 federated.py --aggr mpsa --data cifar10 --attack badnet \
    --num_corrupt 4 --rounds 100 --num_agents 50
```

## 测试与验证

### 运行测试
```bash
python3 test_mpsa.py
```

### 测试内容
- ✅ 层级分解功能
- ✅ 特征提取模块
- ✅ 异常检测机制
- ✅ 历史信誉更新
- ✅ 多轮次防御效果

### 示例输出
```
Trust scores: {
    0: '0.422',  # 恶意客户端，信誉下降
    1: '0.422',  # 恶意客户端，信誉下降  
    2: '0.422',  # 恶意客户端，信誉下降
    3: '0.802',  # 良性客户端，信誉较高
    4: '0.860',  # 良性客户端，信誉较高
    ...
}
```

## 防御优势

### 🎯 **精准检测**
- **多维度覆盖**: 同时检测幅值、稀疏性、方向性异常
- **层级精度**: 能识别仅在特定层注入的后门
- **协同识别**: 有效发现多个攻击者的协作行为

### 🛡️ **鲁棒防护**
- **统计鲁棒**: 使用中位数和MAD避免被极值影响
- **历史记忆**: 持续跟踪客户端行为模式
- **自适应阈值**: 动态调整检测敏感度

### 🔄 **广泛适用**
- **攻击类型**: 支持BadNet、DBA、Neurotoxin、PGD等
- **数据分布**: 适应IID和Non-IID环境
- **网络架构**: 支持任意深度学习模型

### ⚡ **高效实现**
- **并行处理**: 三个特征提取模块可并行执行
- **内存优化**: 分层处理减少内存占用
- **计算效率**: 使用向量化操作加速计算

## 技术创新点

1. **无启发式分层审查**: 摒弃"关键层"假设，全面检查所有层
2. **S²A联合异常检测**: 创新的稀疏-符号协同惩罚机制
3. **AOF邻里检测**: 从距离检测转向邻里一致性检测
4. **HTD历史裁决**: 结合单轮表现和历史信誉的动态评估
5. **鲁棒统计基础**: 全程使用抗离群值的统计方法

## 实验效果

基于测试结果，MPSA防御系统能够：
- ✅ 有效识别恶意客户端（信誉分数显著降低）
- ✅ 保护良性客户端（维持较高信誉分数）
- ✅ 随时间推移增强防御效果（历史记忆机制）
- ✅ 适应不同攻击模式（多维度特征提取）

## 扩展与定制

### 参数调优
```python
# 在mpsa_defense.py中可调整的关键参数
self.alpha = 0.75      # 历史信誉衰减因子
self.tau = 2.0         # Huber函数参数
focus_ratio = 0.2      # S²A群体焦点参数比例
k_neighbors = n//5     # AOF近邻数量
```

### 集成其他方法
MPSA防御系统设计为模块化架构，可以轻松集成到其他联邦学习框架中：

```python
from mpsa_defense import MPSADefense

# 在你的聚合器中
mpsa = MPSADefense(args, n_params, agent_data_sizes)
safe_update = mpsa.aggregate_updates(global_model, client_updates)
```

## 总结

MPSA防御系统代表了联邦学习安全防护的重要进步，通过多模块协同、分层深度分析和历史信誉机制，为联邦学习提供了全面、鲁棒、高效的安全保障。该系统不仅能有效抵御现有的各种后门攻击，还具备适应未来新型攻击的潜力。