param([string]$InputDocx='SCALE_Medical_Images_Integrated_2026-12-05.docx')
$ErrorActionPreference='Stop'
$docPath=[IO.Path]::GetFullPath((Join-Path (Join-Path $PSScriptRoot '..\..\outputs') $InputDocx))
$pdfPath=[IO.Path]::ChangeExtension($docPath,'.pdf')
$wordApp=$null
$wordDoc=$null
try {
    $wordApp=New-Object -ComObject Word.Application
    $wordApp.Visible=$false
    $wordApp.DisplayAlerts=0
    $wordDoc=$wordApp.Documents.Open($docPath,$false,$true)
    $wordDoc.Repaginate()
    $pages=$wordDoc.ComputeStatistics(2)
    $wordDoc.ExportAsFixedFormat($pdfPath,17)
    [PSCustomObject]@{ PDF=$pdfPath; Pages=$pages; NativeMath=$wordDoc.OMaths.Count } | ConvertTo-Json
}
finally {
    if($wordDoc){$wordDoc.Close(0);[void][Runtime.InteropServices.Marshal]::ReleaseComObject($wordDoc)}
    if($wordApp){$wordApp.Quit();[void][Runtime.InteropServices.Marshal]::ReleaseComObject($wordApp)}
    [GC]::Collect()
    [GC]::WaitForPendingFinalizers()
}
