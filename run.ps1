$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
& "C:\pixi_env\.pixi\envs\default\python.exe" main.py @args
