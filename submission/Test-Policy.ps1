param([string]$Archive = (Join-Path $PSScriptRoot 'ECM2027_Policy.tar.gz'))
$ErrorActionPreference = 'Stop'
if (!(Test-Path -LiteralPath $Archive -PathType Leaf)) {
    throw 'Put the image beside this script or pass its path with -Archive.'
}
$actual = (Get-FileHash -LiteralPath $Archive -Algorithm SHA256).Hash
if ($actual -ne '49f3facfc8bfe5a2a345ee4beeaa1f7557b491f85b83a3752f9ac68fee8507cd') {
    throw 'Image checksum mismatch. Check the selected file.'
}
$osType = docker info --format '{{.OSType}}'
if ($LASTEXITCODE -ne 0 -or $osType -ne 'linux') {
    throw 'Start Docker Desktop with Linux containers enabled.'
}
docker image load --input $Archive
if ($LASTEXITCODE -ne 0) { throw 'Image import failed.' }
docker run --rm --platform linux/amd64 --network none ecm27-policy:candidate --self-test
if ($LASTEXITCODE -ne 0) { throw 'Policy self-test failed.' }
Write-Output 'Offline client test passed. Simulator results are still required.'
