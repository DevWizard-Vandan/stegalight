[CmdletBinding()]
param(
    [string]$DatabasePath = (Join-Path (Split-Path -Parent $PSScriptRoot) 'artifacts\desktop_registry.sqlite3'),
    [string]$BackupDir = (Join-Path (Split-Path -Parent $PSScriptRoot) 'artifacts\backups'),
    [int]$KeepCount = 14
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    $python = 'python'
}
if (-not (Test-Path -LiteralPath $DatabasePath -PathType Leaf)) {
    throw "SQLite database not found: $DatabasePath"
}
if ($KeepCount -lt 1) {
    throw 'KeepCount must be at least 1.'
}

New-Item -ItemType Directory -Path $BackupDir -Force | Out-Null
$timestamp = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')
$destDb = Join-Path $BackupDir ("desktop_registry_{0}.sqlite3" -f $timestamp)
$destSha = "$destDb.sha256"

$backupScript = @'
import hashlib, sqlite3, sys
from pathlib import Path

src_path, dst_path = Path(sys.argv[1]), Path(sys.argv[2])
src = sqlite3.connect(src_path, timeout=30.0)
dst = sqlite3.connect(dst_path)
try:
    src.backup(dst)
    row = dst.execute("PRAGMA integrity_check").fetchone()
    if not row or row[0] != "ok":
        raise RuntimeError(f"Backup integrity_check failed: {row}")
finally:
    dst.close()
    src.close()
digest = hashlib.sha256(dst_path.read_bytes()).hexdigest()
print(digest)
'@

$hash = $backupScript | & $python - $DatabasePath $destDb
if ($LASTEXITCODE -ne 0) {
    throw 'SQLite online backup failed.'
}
$hash = ($hash | Select-Object -Last 1).Trim().ToUpperInvariant()
Set-Content -LiteralPath $destSha -Value "$hash  $(Split-Path -Leaf $destDb)" -Encoding ascii

$existing = Get-ChildItem -LiteralPath $BackupDir -Filter 'desktop_registry_*.sqlite3' | Sort-Object Name -Descending
if ($existing.Count -gt $KeepCount) {
    $existing | Select-Object -Skip $KeepCount | ForEach-Object {
        Remove-Item -LiteralPath $_.FullName -Force
        $shaFile = "$($_.FullName).sha256"
        if (Test-Path -LiteralPath $shaFile -PathType Leaf) {
            Remove-Item -LiteralPath $shaFile -Force
        }
    }
}

Write-Output ("Backup verified: {0} (SHA-256: {1})" -f $destDb, $hash)
