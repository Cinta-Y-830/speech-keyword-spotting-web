# Parallel segmented download of Speech Commands v2 (ASCII only to avoid PS encoding issues)
$ErrorActionPreference = "Stop"
$url = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
$outDir = "C:\Users\Administrator\Documents\Trae-CN\temp_20261128_05\speech-kws\data\_sc_v2"
$final = Join-Path $outDir "speech_commands_v0.02.tar.gz"
$n = 32

New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$head = curl.exe -sI $url | Out-String
$lenLine = ($head -split "`n" | Where-Object { $_ -match '(?i)content-length' } | Select-Object -First 1)
$size = [int64](($lenLine -split ':')[1].Trim())
Write-Host ("TOTAL=" + $size + " bytes = " + [math]::Round($size/1MB,1) + " MB, parts=" + $n)

$chunk = [int64][math]::Ceiling($size / $n)
$procs = @()
for ($i = 0; $i -lt $n; $i++) {
    $start = [int64]$i * $chunk
    $end = [int64][math]::Min(($i + 1) * $chunk - 1, $size - 1)
    $part = Join-Path $outDir ("part_{0:D2}" -f $i)
    $cargs = @("-s", "--retry", "8", "--retry-delay", "3", "-r", ($start.ToString() + "-" + $end.ToString()), "-o", $part, $url)
    $p = Start-Process -FilePath "curl.exe" -ArgumentList $cargs -NoNewWindow -PassThru
    $procs += $p
}
Write-Host ("STARTED " + $procs.Count + " downloaders, waiting...")
$procs | Wait-Process
Write-Host "ALL PARTS DONE, merging..."

$out = [System.IO.File]::Open($final, [System.IO.FileMode]::Create)
try {
    for ($i = 0; $i -lt $n; $i++) {
        $part = Join-Path $outDir ("part_{0:D2}" -f $i)
        $in = [System.IO.File]::OpenRead($part)
        try { $in.CopyTo($out) } finally { $in.Close() }
    }
} finally {
    $out.Close()
}

$got = (Get-Item $final).Length
Write-Host ("MERGED got=" + $got + " expected=" + $size)
if ($got -eq $size) {
    Write-Host "SIZE_OK"
    Remove-Item (Join-Path $outDir "part_*") -Force -ErrorAction SilentlyContinue
} else {
    Write-Host "SIZE_MISMATCH"
}
