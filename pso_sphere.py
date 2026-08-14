import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 无界面后端，避免在无显示环境报错
import matplotlib.pyplot as plt

# ==================== 1. 参数设置 ====================
NUM_PARTICLES = 30      # 粒子数量
DIM = 2                 # 搜索空间维度
MAX_ITER = 100          # 迭代次数
W = 0.7                 # 惯性权重
C1 = 1.5                # 个体认知系数（趋向自身历史最优）
C2 = 1.5                # 社会认知系数（趋向全局最优）
BOUND = 5.0             # 搜索范围 [-5, 5]

# ==================== 2. 适应度函数：Sphere ====================
def sphere(position):
    """Sphere 函数：f(x, y) = x^2 + y^2，理论最小值在 (0,0) 处为 0"""
    return np.sum(position ** 2)

# ==================== 3. 初始化 ====================
np.random.seed(42)  # 固定随机种子，保证结果可复现

# 随机初始化位置，范围 [-BOUND, BOUND]
positions = np.random.uniform(-BOUND, BOUND, (NUM_PARTICLES, DIM))
# 速度初始化为零
velocities = np.zeros((NUM_PARTICLES, DIM))

# 个人最优位置 = 当前位置，个人最优适应度 = 当前适应度
pbest_positions = positions.copy()
pbest_fitness = np.array([sphere(p) for p in positions])

# 从个人最优中选出全局最优
gbest_idx = np.argmin(pbest_fitness)
gbest_position = pbest_positions[gbest_idx].copy()
gbest_fitness = pbest_fitness[gbest_idx]

# 记录初始位置分布（用于画图对比）
initial_positions = positions.copy()
# 记录每轮迭代的全局最优适应度（收敛曲线）
convergence = []

# ==================== 4. 迭代循环 ====================
print("=" * 55)
print("粒子群优化（PSO）求解 Sphere 函数最小值")
print(f"参数: 粒子数={NUM_PARTICLES}  维度={DIM}  迭代={MAX_ITER}  "
      f"w={W}  c1={C1}  c2={C2}  范围=[-{BOUND},{BOUND}]")
print("=" * 55)

for it in range(MAX_ITER):
    for i in range(NUM_PARTICLES):
        fitness = sphere(positions[i])

        # 更新个人最优（pbest）
        if fitness < pbest_fitness[i]:
            pbest_fitness[i] = fitness
            pbest_positions[i] = positions[i].copy()

        # 更新全局最优（gbest）
        if fitness < gbest_fitness:
            gbest_fitness = fitness
            gbest_position = positions[i].copy()

    # 更新速度与位置（向量化计算）
    r1 = np.random.uniform(0, 1, (NUM_PARTICLES, DIM))
    r2 = np.random.uniform(0, 1, (NUM_PARTICLES, DIM))
    velocities = (W * velocities
                  + C1 * r1 * (pbest_positions - positions)
                  + C2 * r2 * (gbest_position - positions))
    positions = positions + velocities
    # 边界处理：超出搜索范围则拉回边界
    positions = np.clip(positions, -BOUND, BOUND)

    convergence.append(gbest_fitness)

    if (it + 1) % 10 == 0 or it == 0:
        print(f"迭代 {it + 1:3d}/{MAX_ITER}   全局最优适应度 = {gbest_fitness:.8f}")

# ==================== 5. 输出最终结果 ====================
print("=" * 55)
print("优化完成！")
print(f"最终全局最优位置: ({gbest_position[0]:.8f}, {gbest_position[1]:.8f})")
print(f"最终全局最优适应度: {gbest_fitness:.8f}")
print(f"理论最优位置: (0.00000000, 0.00000000)")
print(f"理论最优值: 0.00000000")
print("=" * 55)

# ==================== 6. 画图 ====================
# 中文显示设置
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 7. 程序运行前自动创建 results/ 文件夹
os.makedirs("results", exist_ok=True)

# 图1：收敛曲线
plt.figure(figsize=(8, 5))
plt.plot(range(1, MAX_ITER + 1), convergence, 'b-', linewidth=2)
plt.title("PSO 收敛曲线（Sphere 函数）")
plt.xlabel("迭代次数")
plt.ylabel("全局最优适应度")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/convergence.png", dpi=150)
plt.close()
print("已保存图片: results/convergence.png")

# 图2：粒子运动轨迹对比（初始 vs 最终）
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 左图：初始位置分布
axes[0].scatter(initial_positions[:, 0], initial_positions[:, 1],
                c='orange', s=45, edgecolors='k', alpha=0.8)
axes[0].set_xlim(-BOUND, BOUND)
axes[0].set_ylim(-BOUND, BOUND)
axes[0].set_title("初始粒子位置分布")
axes[0].set_xlabel("x")
axes[0].set_ylabel("y")
axes[0].grid(True, alpha=0.3)

# 右图：最终位置分布（含全局最优标记）
axes[1].scatter(positions[:, 0], positions[:, 1],
                c='green', s=45, edgecolors='k', alpha=0.8, label='粒子')
axes[1].scatter([gbest_position[0]], [gbest_position[1]],
                c='red', s=220, marker='*', zorder=5, label='全局最优')
axes[1].set_xlim(-BOUND, BOUND)
axes[1].set_ylim(-BOUND, BOUND)
axes[1].set_title("最终粒子位置分布")
axes[1].set_xlabel("x")
axes[1].set_ylabel("y")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("results/trajectory.png", dpi=150)
plt.close()
print("已保存图片: results/trajectory.png")
print("全部完成！")
