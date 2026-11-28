# Builds Sort.exe with MSBuild from Visual Studio 2022 (CUDA 12.8 required).
# Usage: .\build.ps1 [-Configuration Release|Debug]
param([ValidateSet('Release', 'Debug')][string]$Configuration = 'Release')

$ErrorActionPreference = 'Stop'
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$msbuild = & $vswhere -latest -products * -requires Microsoft.Component.MSBuild -find 'MSBuild\**\Bin\MSBuild.exe' |
    Select-Object -First 1
if (-not $msbuild) { throw 'MSBuild not found. Install Visual Studio 2022 with the C++ and CUDA workloads.' }

& $msbuild (Join-Path $PSScriptRoot 'Sort.sln') /m /nologo /v:minimal "/p:Configuration=$Configuration" /p:Platform=x64
if ($LASTEXITCODE -ne 0) { throw "Build failed (exit code $LASTEXITCODE)" }
Write-Host "Built $(Join-Path $PSScriptRoot "x64\$Configuration\Sort.exe")"
