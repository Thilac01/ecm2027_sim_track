# Build and test the candidate on Docker Desktop with Linux containers.
[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$tag = 'ecm27-policy:candidate'
$destination = Join-Path $PSScriptRoot 'dist'
$archive = Join-Path $destination ("ecm27-policy-{0}.tar" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
$model = Join-Path $PSScriptRoot 'app/model.npz'
$expected = 'e755369056735e03af6062740078d435c68f33d80acf0714dc81609b894c14c0'
if ((Get-FileHash -LiteralPath $model -Algorithm SHA256).Hash -ne $expected) {
    throw 'The model differs from the packaged candidate. Review it and update the expected digest before rebuilding.'
}
docker build --platform linux/amd64 --tag $tag $PSScriptRoot
if ($LASTEXITCODE -ne 0) { throw 'Docker build failed.' }
docker run --rm --network none --platform linux/amd64 $tag --self-test
if ($LASTEXITCODE -ne 0) { throw 'Offline self-test failed. No archive was exported.' }
New-Item -Path $destination -ItemType Directory -Force | Out-Null
docker image save --output $archive $tag
if ($LASTEXITCODE -ne 0) { throw 'Image export failed.' }
Get-FileHash -LiteralPath $archive -Algorithm SHA256 | Format-List
Write-Host "Docker image archive saved to $archive"
Write-Host 'Simulator validation and competition upload are separate steps.'
