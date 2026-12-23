# Safely appends Day 01 Cycle 2 to D:\KAIN CORP\R1\Daily_works\Research_Daily_Log.docx
# WITHOUT overwriting or deleting Day 01 Morning entry.

$ErrorActionPreference = "Stop"
Set-Location "D:\KAIN CORP\R1"

python src\append_d02_docx.py

Write-Host "`n--- Verified Daily_works Files ---"
Get-ChildItem "D:\KAIN CORP\R1\Daily_works" | Format-Table Name, Length, LastWriteTime -AutoSize

Write-Host "--- Verified Notebook Inbox Notes ---"
Get-ChildItem "D:\KAIN CORP\R1\notebook_inbox" -Filter "D01*.md" | Format-Table Name, Length, LastWriteTime -AutoSize
