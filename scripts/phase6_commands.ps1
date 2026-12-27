# NAURA-RL-TopOpt 第六阶段：完整可复制 PowerShell 命令（DEMO / NOT OFFICIAL）
# 用法：cd . ; .\scripts\phase6_commands.ps1
# 仅运行低成本物理审计 / 网格研究 / 基准对照；正式训练与 COMSOL 段以 [USER ONLY] 标注，默认不执行。
# 预计总耗时：约 15-20 分钟（CPU，单线程稀疏直接解）。

$ErrorActionPreference = "Stop"
Set-Location "."
$PY = "E:\Apps\Python312\python.exe"
if (-not (Test-Path $PY)) { $PY = "python" }
$env:PYTHONPATH = ".\src"

Write-Host "===== 0. 环境诊断与数值验证 ====="
& $PY -m naura_topopt doctor
& $PY -m naura_topopt validate

Write-Host "===== 1. 任务一：网格一致性与收敛性审计（6 网格嵌套族 + A0-A3 消融）====="
# 产物：runs/mesh_<ts>/mesh_study.json；约 3-5 分钟（161x113 = 18193 节点）
& $PY -m naura_topopt mesh-study --grids 21 41 61 81 121 161 --output runs

Write-Host "===== 2. 任务二：传热机理审计（边界条件 / 热收支 / 热阻分解 / k_void 极限）====="
# 产物：runs/thermal_<ts>/thermal_audit.json
& $PY -m naura_topopt thermal-audit --output runs

Write-Host "===== 3. 任务三 + 任务四：目标函数可行性与设计域/约束重构 ====="
# 产物：runs/objective_<ts>/objective_study.json（含 volume/target/headroom/constraint 四组扫描）
& $PY -m naura_topopt objective-study --output runs

Write-Host "===== 4. 任务五：v2 模型统一基准（8 方法 + 2x 网格细化核对）====="
# 产物：runs/v2bench_<ts>/v2_benchmark.json + design_*.npy；约 75 秒
& $PY -m naura_topopt v2-bench --output runs

Write-Host "===== 5. 任务五补充：直接在 121x85 上自重跑（不做上采样）====="
# 用途：核对"上采样细化"与"细网格自适应"结论是否一致（可选，约 3 分钟）
& $PY -m naura_topopt v2-bench --grid 121 85 --no-refine --output runs

Write-Host "===== 6. 任务六：重绘全部 phase6 图（从 runs 产物，不重算 PDE）====="
# 产物：figures/phase6/*.png（8 张）
& $PY scripts\render_phase6.py

Write-Host "===== 7. 回归测试（含对流边界回归、v2 优于 Original 回归）====="
& $PY -m pytest tests -q
& $PY -m pytest tests\unit\test_phase6.py -v

Write-Host "===== 8. CLI 冒烟（23 命令 --help）====="
& $PY -c "import subprocess,sys; from naura_topopt.cli import COMMANDS; bad=[n for n,_ in COMMANDS if subprocess.run([sys.executable,'-m','naura_topopt',n,'--help'],capture_output=True).returncode!=0]; print('commands=',len(COMMANDS),'failures=',bad)"

Write-Host "===== 9. 字节码编译检查 ====="
& $PY -m compileall -q src scripts tests
Write-Host "compileall OK"

# ---------------------------------------------------------------------------
# [USER ONLY] 以下段落仅在用户明确要求、并自行启动时执行。
# 智能体不会自动运行正式 SAC 训练、代理模型训练、大规模数据生成或 COMSOL 求解，
# 也不会修改 PowerShell 执行策略或绕过 COMSOL 许可证。
# ---------------------------------------------------------------------------
<#
Write-Host "===== 正式 SAC 训练（用户手动；前置条件见 reports/phase6_delivery.md Q4）====="
# 注意：在 demo_2d_v2 上不建议直接投产（C1/C3/C5 不满足），
# 应先完成 demo_2d_v3（多热源 + 侧置冷板 + 障碍）并复验布局余量。
& $PY -m naura_topopt train-rl --config configs\sac_real_train.yaml --timesteps 20000 --seed 0 --device cuda

Write-Host "===== 代理模型训练（用户手动）====="
& $PY -m naura_topopt generate-data --config configs\demo_2d_v2.yaml --samples 2000
& $PY -m naura_topopt train-surrogate --config configs\demo_2d_v2.yaml

Write-Host "===== COMSOL 高保真交叉验证（需合法授权；当前 BLOCKED / UNVERIFIED）====="
& $PY -m naura_topopt verify --design runs\v2bench_<ts>\design_MultiStart.npy
#>

Write-Host "第六阶段低成本链路完成。所有结果 DEMO / NOT OFFICIAL。"
