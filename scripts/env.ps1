$projectDir = Split-Path $PSScriptRoot -Parent
$env:HF_HOME = Join-Path $projectDir 'cache\huggingface'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:UV_CACHE_DIR = Join-Path (Split-Path $projectDir -Parent) 'tools\uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path (Split-Path $projectDir -Parent) 'tools\python'

