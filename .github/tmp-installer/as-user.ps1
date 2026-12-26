$out = 'C:\t\logs\as-user.txt'
try { C:\t\test.ps1 as-user *>&1 | Out-File $out -Encoding utf8 -Width 200 }
catch { "$_" | Out-File $out -Encoding utf8 -Append; exit 1 }
