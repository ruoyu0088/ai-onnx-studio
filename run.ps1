$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
& "C:\pixi_env\.pixi\envs\default\pythonw.exe" main.py @args
