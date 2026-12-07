# Windows / RTX 4060 setup

Use an isolated environment in `E:\DEEPSEEK COT`. Checking only the default Python is insufficient to establish whether GPU environments exist. Inventory other Conda and virtual environments and test a small CUDA forward/backward operation before deciding to reinstall PyTorch.

An existing CUDA-enabled PyTorch environment may be reusable, but fine-tuning dependencies and compatibility still require separate validation. Avoid changing another project's environment without reviewing the dependency changes. No R1 model has been loaded or trained yet.

The setup below remains an alternative clean installation, not a claim that the computer lacks GPU environments. The development session could not access WSL, so WSL installation is not assumed.

## 1. Get the source

If the folder is empty:

```powershell
Set-Location 'E:\DEEPSEEK COT'
git clone https://github.com/ada-jh4026/DeepSeek-R1-Distill-Qwen-1.5B-4-bit-QLoRA-COT.git .
```

If it already contains project files, inspect them before cloning or copying. Do not overwrite an existing checkout.

## 2. Put environment and caches on E:

Run from the project folder, in each new PowerShell session:

```powershell
$env:HF_HOME = Join-Path (Get-Location) '.cache\huggingface'
$env:PIP_CACHE_DIR = Join-Path (Get-Location) '.cache\pip'
$env:TEMP = Join-Path (Get-Location) '.cache\tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:HF_HOME,$env:PIP_CACHE_DIR,$env:TEMP | Out-Null
python -m venv .venv
```

Activation is unnecessary: use `.\.venv\Scripts\python.exe` explicitly, so PowerShell execution policy need not change.

## 3. Install dependencies

The following CUDA 12.6 PyTorch wheel family targets the existing 566.26 driver without requiring a CUDA Toolkit installation. Validate with the doctor command; driver/runtime/library compatibility has not yet been tested on this machine.

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install 'setuptools>=68' wheel
.\.venv\Scripts\python.exe -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-build-isolation
.\.venv\Scripts\python.exe -m cotlab.doctor
.\.venv\Scripts\python.exe -m pip freeze > environment-lock.txt
```

bitsandbytes has Windows NVIDIA builds; the exact environment still needs a real GPU smoke test. Do not upgrade the entire global environment to fix one dependency. `CUDA Version` in nvidia-smi is driver capability, not proof that the installed PyTorch has CUDA.

## 4. Prepare, baseline and smoke test

Close Wallpaper Engine and GPU-heavy applications. Keep enough free disk space for the base model, Python wheels, data and checkpoints (plan roughly 15�C25 GB; actual use varies).

```powershell
.\.venv\Scripts\python.exe -m cotlab.prepare --config configs/local.json
.\.venv\Scripts\python.exe -m cotlab.train --config configs/local.json --policy random --smoke
```

Preparation streams source data. It fails if insufficient complete, verified, short trace pairs are found. Read `data/prepared/manifest.json`, then use a NEW data_dir when changing selection settings. Never fix insufficient data by silently truncating answers.

If out of memory: inspect free VRAM; close GPU applications; use a separate config with max_length 1024 and a fresh data_dir. Changing length changes the experimental population, so prepare and rerun both policies. Gradient accumulation does not reduce the memory of a single example. Long generation caps can also exhaust VRAM.

## 5. Full experiment

Run the commands in README using `.\.venv\Scripts\python.exe`. For additional seeds use `--seed 43` and `--seed 44`; keep prepared data unchanged. First run validation; test only after settings are frozen. Training repeats the selected corpus to meet the exact token budget; `epochs_started` is recorded. This is not a fixed-epoch comparison.

If a run fails, its directory is retained. There is no exact optimizer/RNG resume implementation: rerun from the base in a fresh runs_dir. Final adapters are saved only after successful completion; no resumable intermediate checkpoint is promised.

Never commit downloaded data, weights or raw output dumps. Commit a reviewed summary and small metrics artifacts only after checking that they contain no credentials.
