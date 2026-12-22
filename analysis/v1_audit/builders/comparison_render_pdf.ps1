<#
Renders pages of a PDF to PNG with Windows' own PDF renderer (Windows.Data.Pdf), so nothing has to be installed.
Used once to get the printed article's pages for comparison_published_crops.py.

  powershell -File comparison_render_pdf.ps1 -Pdf <article.pdf> -OutDir <pages_dir> [-Dpi 200] [-First 0] [-Last -1]

Pages are written as page_01.png, page_02.png, ... (1-based); -First/-Last are 0-based page indices. At -Dpi 200 a page
comes out about 2068 px wide on a display scaled to 125%.
#>
param(
    [Parameter(Mandatory = $true)][string]$Pdf,
    [Parameter(Mandatory = $true)][string]$OutDir,
    [int]$Dpi = 150,
    [int]$Width = 2068,
    [int]$First = 0,
    [int]$Last = -1
)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime]
$null = [Windows.Data.Pdf.PdfDocument, Windows.Data.Pdf, ContentType = WindowsRuntime]
$null = [Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Storage.Streams, ContentType = WindowsRuntime]
$null = [Windows.Storage.Streams.DataReader, Windows.Storage.Streams, ContentType = WindowsRuntime]

$extensions = [System.WindowsRuntimeSystemExtensions].GetMethods()
$asTaskOp = ($extensions | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
$asTaskAction = ($extensions | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncAction' })[0]

function Wait-Op($op, [Type]$type) {
    $task = $asTaskOp.MakeGenericMethod($type).Invoke($null, @($op))
    $null = $task.Wait(-1)
    return $task.Result
}
function Wait-Action($op) {
    $task = $asTaskAction.Invoke($null, @($op))
    $null = $task.Wait(-1)
}

if (-not (Test-Path -LiteralPath $OutDir)) { $null = New-Item -ItemType Directory -Path $OutDir }
$file = Wait-Op ([Windows.Storage.StorageFile]::GetFileFromPathAsync($Pdf)) ([Windows.Storage.StorageFile])
$doc = Wait-Op ([Windows.Data.Pdf.PdfDocument]::LoadFromFileAsync($file)) ([Windows.Data.Pdf.PdfDocument])
$count = [int]$doc.PageCount
if ($Last -lt 0 -or $Last -ge $count) { $Last = $count - 1 }
"pages: $count (rendering $First..$Last at $Dpi dpi)"
for ($i = $First; $i -le $Last; $i++) {
    $page = $doc.GetPage([uint32]$i)
    $stream = New-Object Windows.Storage.Streams.InMemoryRandomAccessStream
    $opts = New-Object Windows.Data.Pdf.PdfPageRenderOptions
    $opts.DestinationWidth = if ($Width -gt 0) { [uint32]$Width } else { [uint32]([math]::Round($page.Size.Width * $Dpi / 96)) }
    Wait-Action ($page.RenderToStreamAsync($stream, $opts))
    $size = [uint32]$stream.Size
    $reader = New-Object Windows.Storage.Streams.DataReader($stream.GetInputStreamAt(0))
    $null = Wait-Op ($reader.LoadAsync($size)) ([uint32])
    $bytes = New-Object byte[] $size
    $reader.ReadBytes($bytes)
    $target = Join-Path $OutDir ("page_{0:D2}.png" -f ($i + 1))
    [System.IO.File]::WriteAllBytes($target, $bytes)
    "page {0}: {1:N0} KB" -f ($i + 1), ($size / 1KB)
    $reader.Dispose(); $stream.Dispose(); $page.Dispose()
}
