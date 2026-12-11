# 24 线程分段并发下载 Speech Commands v2，然后用 .NET 文件流合并
$ErrorActionPreference = "Stop"
$url = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
$outDir = "C:\Users\Administrator\Documents\Trae-CN\temp_20261128_05\speech-kws\data\_sc_v2"
$final = Join-Path $outDir "speech_commands_v0.02.tar.gz"
$n = 24

New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$head = curl.exe -sI $url | Out-String
$lenLine = ($head -split "`n" | Where-Object { $_ -match '(?i)content-length' } | Select-Object -First 1)
$size = [int64](($lenLine -split ':')[1].Trim())
Write-Host "总字节数: $size ($([math]::Round($size/1MB,1)) MB), 分 $n 段"

$chunk = [int64][math]::Ceiling($size / $n)
$procs = @()
for ($i = 0; $i -lt $n; $i++) {
    $start = [int64]$i * $chunk
    $end = [int64][math]::Min(($i + 1) * $chunk - 1, $size - 1)
    $part = Join-Path $outDir ("part_{0:D2}" -f $i)
    $cargs = @("-s", "--retry", "5", "--retry-delay", "3", "-r", "$start-$end", "-o", $part, $url)
    $p = Start-Process -FilePath "curl.exe" -ArgumentList $cargs -NoNewWindow -PassThru
    $procs += $p
}
Write-Host "已启动 $($procs.Count) 个下载进程，等待完成..."
$procs | Wait-Process
Write-Host "所有分段下载完成，开始合并..."

$out = [System.IO.File]::Open($final, [System.IO.FileMode]::Create)
try {
    for ($i = 0; $i -lt $n; $i++) {
        $part = Join-Path $outDir ("part_{0:D2}" -f $i)
        $bytes = [System.IO.File]::ReadAllBytes($part)
        $out.Write($bytes, 0, $bytes.Length)
    }
} finally {
    $out.Close()
}

$got = (Get-Item $final).Length
Write-Host "合并完成: $got 字节 (期望 $size)"
if ($got -eq $size) {
    Write-Host "SIZE_OK"
    Remove-Item (Join-Path $outDir "part_*") -Force -ErrorAction SilentlyContinue
} else {
    Write-Host "SIZE_MISMATCH"
}
