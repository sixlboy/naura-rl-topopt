# 离线安装 / wheelhouse 方案

若机器无法联网或受组织网络策略限制，禁止绕过策略，按以下正规流程：

## 1. 在联网的同类机器准备 wheelhouse

```powershell
mkdir wheelhouse
python -m pip download -d wheelhouse numpy scipy matplotlib pandas PyYAML "pydantic>=2" scikit-learn tqdm rich pytest
python -m pip download -d wheelhouse gymnasium stable-baselines3 tensorboard
python -m pip download -d wheelhouse --extra-index-url https://download.pytorch.org/whl/cu130 torch
```

## 2. 拷贝到目标机器后离线安装

```powershell
python -m pip install --no-index --find-links .\wheelhouse -e .
python -m pip install --no-index --find-links .\wheelhouse -e ".[all]"
```

## 3. 版本匹配提示
- Python 3.13 需要 cp313 wheel；首选 Python 3.11（cp311 wheel 生态更全）。
- torch CUDA wheel 需与驱动兼容（本机驱动 CUDA 13.1，向下兼容低版本 CUDA wheel）。
- COMSOL/MPh 必须通过官方渠道安装，本项目不提供其离线包。

## 4. 验证
```powershell
python -m naura_topopt doctor
python -m naura_topopt validate
```
