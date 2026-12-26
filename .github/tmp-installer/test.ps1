param([string]$Case)
$ErrorActionPreference = 'Stop'
$logs = 'C:\t\logs'; New-Item -ItemType Directory -Force $logs | Out-Null
$v0 = (Get-Item C:\t\bytx_transcribe-0.1.0-*.whl).FullName
$v1 = (Get-Item C:\t\bytx_transcribe-0.1.1-*.whl).FullName
$bin = "$env:USERPROFILE\.local\bin"
$bytx = "$bin\bytx.exe"
$hosts = "$env:SystemRoot\System32\drivers\etc\hosts"

function Assert($ok, $what) { if ($ok) { "PASS  $what" } else { throw "FAIL  $what" } }

# A PC that has neither uv nor Python.
function Clear-Runner {
    Remove-Item -Recurse -Force C:\Windows\py.exe, C:\Windows\pyw.exe, C:\hostedtoolcache\windows\Python, HKLM:\SOFTWARE\Python, HKLM:\SOFTWARE\WOW6432Node\Python, HKCU:\Software\Python -ErrorAction SilentlyContinue
    foreach ($scope in 'Machine', 'User') {
        $p = [Environment]::GetEnvironmentVariable('Path', $scope) -split ';' | Where-Object { $_ -and $_ -notmatch 'python|pipx|conda|\.cargo|\.local|chocolatey|strawberry|msys|mingw' }
        [Environment]::SetEnvironmentVariable('Path', ($p -join ';'), $scope)
    }
    $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')
    foreach ($c in 'uv', 'python', 'py', 'ffmpeg', 'deno', 'ollama') { Assert (-not (Get-Command $c -EA SilentlyContinue | Where-Object Source -notlike '*WindowsApps*')) "$c is not on PATH" }
    Remove-Item Env:GITHUB_PATH -EA SilentlyContinue
}

function Invoke-Setup($Name, $Extra) {
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $free = (Get-PSDrive C).Free
    $p = Start-Process C:\t\bytx-setup.exe -PassThru -ArgumentList (@('/VERYSILENT', '/SUPPRESSMSGBOXES', "/LOG=$logs\$Name-inno.log") + $Extra)
    $null = $p.Handle
    if (-not $p.WaitForExit(2400000)) { Copy-Item "$env:TEMP\bytx-install.log" "$logs\$Name-install.log" -EA SilentlyContinue; throw "$Name hangs" }
    Copy-Item "$env:TEMP\bytx-install.log" "$logs\$Name-install.log" -EA SilentlyContinue
    Write-Host ("== {0}: exit {1}, {2:n0} s, {3:n2} GB of disk" -f $Name, $p.ExitCode, $sw.Elapsed.TotalSeconds, (($free - (Get-PSDrive C).Free) / 1e9))
    Get-Content "$logs\$Name-install.log" -Encoding UTF8 -Tail 25 | Write-Host
    $p.ExitCode
}

function Test-Shortcuts([bool]$Expected = $true) {
    foreach ($f in 'Desktop', 'Programs') {
        $lnk = [Environment]::GetFolderPath($f) + '\bytx.lnk'
        if (-not $Expected) { Assert (-not (Test-Path $lnk)) "no shortcut in $f"; continue }
        Assert (Test-Path $lnk) "$lnk exists"
        $l = (New-Object -ComObject Shell.Application).NameSpace((Split-Path $lnk)).ParseName('bytx.lnk').GetLink
        Assert (($l.Path -eq $bytx) -and ($l.Arguments -eq 'serve')) "it runs $($l.Path) $($l.Arguments)"
    }
}

function Get-Library { Get-ChildItem -Recurse -File "$env:USERPROFILE\bytx" | Get-FileHash | ForEach-Object { "$($_.Path) $($_.Hash)" } }

function Test-Installed($Version) {
    Assert (Test-Path $bytx) "$bytx exists"
    $list = & "$bin\uv.exe" tool list; $list
    Assert ("$list" -match "bytx-transcribe v$([regex]::Escape($Version))") "version is $Version"
    & $bytx --help | Out-Null; Assert ($LASTEXITCODE -eq 0) 'bytx --help'
    cmd /c "`"$bytx`" doctor 2>&1"; Assert ($LASTEXITCODE -eq 0) 'bytx doctor (both models present and loadable)'
    Test-Shortcuts
}

switch ($Case) {
    'e2e' {
        Clear-Runner
        Assert ((Invoke-Setup first "/PACKAGE=$v0") -eq 0) 'first install exits 0'
        Test-Installed 0.1.0
        '-- sizes'
        foreach ($d in "$env:LOCALAPPDATA\uv\cache", "$env:APPDATA\uv", "$env:USERPROFILE\.cache\huggingface", $bin) { '{0:n3} GB  {1}' -f ((Get-ChildItem -Recurse -File $d -EA SilentlyContinue | Measure-Object Length -Sum).Sum / 1e9), $d }
        Set-Content "$env:USERPROFILE\bytx\config.toml" "[asr]`ndevice = `"cpu`""
        Set-Content "$env:USERPROFILE\bytx\glossary.txt" 'mine'
        & $bytx status
        $before = Get-Library; $before
        Assert ((Invoke-Setup second "/PACKAGE=$v1") -eq 0) 'second install exits 0'
        Assert ("$before" -and ("$before" -eq "$(Get-Library)")) 'the library is byte-identical'
        Test-Installed 0.1.1
        & $bytx status
    }
    'failures' {
        Clear-Runner
        $original = Get-Content $hosts -Raw
        Add-Content $hosts "`r`n127.0.0.1 astral.sh"; ipconfig /flushdns | Out-Null
        Assert ((Invoke-Setup no-uv "/PACKAGE=$v0") -eq 7) 'uv download blocked: setup exits 7'
        Set-Content $hosts $original
        Assert ((Invoke-Setup no-package '/PACKAGE=bytx-no-such-package-xyz') -eq 7) 'package missing: setup exits 7'
        Assert ((Invoke-Setup default-package @()) -eq 7) 'default package, not on PyPI yet: setup exits 7'
        Add-Content $hosts "`r`n127.0.0.1 huggingface.co"; ipconfig /flushdns | Out-Null
        Assert ((Invoke-Setup no-models "/PACKAGE=$v0") -eq 7) 'model download blocked: setup exits 7'
        Set-Content $hosts $original
        Test-Shortcuts $false
        # What an upgrade does while bytx is open, with and without the guard.
        Copy-Item "$env:SystemRoot\System32\ping.exe" C:\t\bytx.exe
        $open = Start-Process C:\t\bytx.exe '-t 127.0.0.1' -PassThru -WindowStyle Hidden
        Assert ((Invoke-Setup bytx-open "/PACKAGE=$v1") -eq 7) 'bytx open: setup exits 7'
        Stop-Process $open.Id
        $open = Start-Process $bytx 'setup --force' -PassThru -WindowStyle Hidden; Start-Sleep 6
        "running: $((Get-Process bytx).Path)"
        $ErrorActionPreference = 'Continue'
        & "$bin\uv.exe" tool install --reinstall --python 3.12 $v1; "-- unguarded upgrade of a running bytx, all packages changed: uv exit $LASTEXITCODE"
        Get-Process bytx, python -EA SilentlyContinue | Stop-Process -Force; Start-Sleep 2
        & $bytx --help | Out-Null; "-- bytx --help afterwards: exit $LASTEXITCODE"
        exit 0
    }
    'gpu' {
        Clear-Runner
        Add-Type -OutputAssembly "$env:SystemRoot\System32\nvidia-smi.exe" -OutputType ConsoleApplication -TypeDefinition 'class P { static int Main() { System.Console.WriteLine("GPU 0: Pretend (UUID: 0)"); return 0; } }'
        Assert ((Invoke-Setup gpu "/PACKAGE=$v0") -eq 0) 'install with an nvidia-smi in System32 exits 0'
        Assert (Test-Path "$env:APPDATA\uv\tools\bytx-transcribe\Lib\site-packages\nvidia\cublas") 'the gpu extra is installed'
        Test-Installed 0.1.0
    }
    'ollama' {
        Clear-Runner
        Assert ((Invoke-Setup ollama @("/PACKAGE=$v0", '/TASKS=ollama')) -eq 0) 'install with Ollama exits 0'
        $env:Path += ";$env:LOCALAPPDATA\Programs\Ollama"
        $models = ollama list; $models
        Assert (("$models" -match 'bge-m3') -and ("$models" -match 'gemma3:4b')) 'both Ollama models are there'
        Test-Installed 0.1.0
        '{0:n2} GB  Ollama models' -f ((Get-ChildItem -Recurse -File "$env:USERPROFILE\.ollama" | Measure-Object Length -Sum).Sum / 1e9)
        '{0:n2} GB  Ollama program' -f ((Get-ChildItem -Recurse -File "$env:LOCALAPPDATA\Programs\Ollama" | Measure-Object Length -Sum).Sum / 1e9)
        Get-Process 'ollama*' | Stop-Process -Force; Start-Sleep 3
        Assert ((Invoke-Setup ollama-stopped @("/PACKAGE=$v0", '/TASKS=ollama')) -eq 0) 'Ollama installed but not running: exits 0'
        ollama list; Assert ($LASTEXITCODE -eq 0) 'Ollama runs again'
    }
    { $_ -like 'user-*' } {
        Clear-Runner
        $name = if ($Case -like '*bangla*') { 'হাসান খান' } else { 'hasan' }
        Set-Content C:\t\mode.txt $Case
        $pw = ConvertTo-SecureString "Aa1!$([guid]::NewGuid())" -AsPlainText -Force
        New-LocalUser $name -Password $pw | Out-Null
        Add-LocalGroupMember -Group Users -Member $name
        icacls C:\t /grant 'Everyone:(OI)(CI)F' | Out-Null
        $cred = New-Object PSCredential $name, $pw
        $p = Start-Process powershell -Credential $cred -LoadUserProfile -WorkingDirectory C:\t -PassThru -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File C:\t\as-user.ps1'
        $null = $p.Handle
        if (-not $p.WaitForExit(2400000)) { Get-Content "$logs\as-user.txt" -Encoding UTF8; throw 'hangs' }
        Get-Content "$logs\as-user.txt" -Encoding UTF8
        Assert ($p.ExitCode -eq 0) "everything works for a user called $name"
    }
    'arm' {
        Add-Type -AssemblyName System.Windows.Forms, System.Drawing
        $p = Start-Process C:\t\bytx-setup.exe '/LANG=bn' -PassThru; Start-Sleep 12
        $bmp = New-Object Drawing.Bitmap 1024, 768; [Drawing.Graphics]::FromImage($bmp).CopyFromScreen(0, 0, 0, 0, $bmp.Size); $bmp.Save("$logs\arm.png")
        Get-Process *setup* | Stop-Process -Force
        Assert ((Invoke-Setup arm "/PACKAGE=$v0") -ne 0) 'refused on Arm'
        Assert (-not (Test-Path "$bin\uv.exe")) 'nothing was installed'
    }
    'as-user' {
        "user $env:USERNAME, profile $env:USERPROFILE, temp $env:TEMP"
        $mode = "$(Get-Content C:\t\mode.txt)"
        if ($mode -like '*direct*') {
            powershell -NoProfile -ExecutionPolicy Bypass -File C:\t\install.ps1 -NoPause -Package $v0
            Assert ($LASTEXITCODE -eq 0) 'install.ps1 on its own exits 0'
        } else {
            $extra = @("/PACKAGE=$v0");
            Assert ((Invoke-Setup $mode $extra) -eq 0) "setup $extra exits 0"
        }
        Test-Installed 0.1.0
    }
    'ui' {
        Clear-Runner
        Add-Type -AssemblyName System.Windows.Forms, System.Drawing, UIAutomationClient, UIAutomationTypes
        function Save-Screen($Name) {
            $b = [Windows.Forms.Screen]::PrimaryScreen.Bounds
            $bmp = New-Object Drawing.Bitmap $b.Width, $b.Height
            [Drawing.Graphics]::FromImage($bmp).CopyFromScreen(0, 0, 0, 0, $bmp.Size)
            $bmp.Save("$logs\$Name.png"); "saved $Name"
        }
        function Push-Button($Text) {
            $c = New-Object Windows.Automation.PropertyCondition ([Windows.Automation.AutomationElement]::NameProperty), $Text
            foreach ($i in 1..60) {
                $e = [Windows.Automation.AutomationElement]::RootElement.FindFirst('Descendants', $c)
                if ($e -and $e.Current.IsEnabled) { $e.GetCurrentPattern([Windows.Automation.InvokePattern]::Pattern).Invoke(); "pushed $Text"; return }
                Start-Sleep 1
            }
            Save-Screen "no-button"; throw "no button '$Text'"
        }
        function Wait-Log($Text) {
            foreach ($i in 1..1200) { if ((Get-Content "$env:TEMP\bytx-install.log" -Raw -Encoding UTF8 -EA SilentlyContinue) -match $Text) { return }; Start-Sleep 1 }
            throw "no '$Text' in the log"
        }
        # Failure first: nothing is installed yet.
        $p = Start-Process C:\t\bytx-setup.exe '/PACKAGE=bytx-no-such-package-xyz' -PassThru; $null = $p.Handle
        Start-Sleep 5; Save-Screen 1-language
        Push-Button 'ঠিক আছে'; Start-Sleep 3; Save-Screen 2-tasks
        Push-Button 'বাতিল'; Start-Sleep 2; Save-Screen 3-cancel; Push-Button 'No'; Start-Sleep 1
        Push-Button 'ইনস্টল করুন'; Wait-Log 'was not installed'; Start-Sleep 4; Save-Screen 4-failed
        Push-Button 'বাতিল'; [void]$p.WaitForExit(20000); "failed setup, exit $($p.ExitCode)"; Assert ($p.ExitCode -ne 0) 'a failed setup never reports success'
        # The user closes the black window halfway.
        $w = Add-Type -PassThru -Name C -Namespace T -MemberDefinition '[DllImport("user32.dll", CharSet=CharSet.Unicode)] public static extern IntPtr FindWindow(string c, string t); [DllImport("user32.dll")] public static extern bool PostMessage(IntPtr h, uint m, IntPtr w, IntPtr l);'
        $p = Start-Process C:\t\bytx-setup.exe "/PACKAGE=$v0" -PassThru; $null = $p.Handle
        Push-Button 'ঠিক আছে'; Push-Button 'ইনস্টল করুন'; Start-Sleep 5
        $h = $w::FindWindow('CASCADIA_HOSTING_WINDOW_CLASS', 'Administrator: Windows PowerShell'); "black window $h"; Assert ($h -ne 0) 'found the black window'
        [void]$w::PostMessage($h, 0x10, 0, 0); Start-Sleep 5; Save-Screen 4b-closed
        Push-Button 'বাতিল'; [void]$p.WaitForExit(20000); "exit $($p.ExitCode)"; Assert ($p.ExitCode -eq 7) 'closing the black window is reported as a failure'
        # Success.
        Remove-Item "$env:TEMP\bytx-install.log"
        $p = Start-Process C:\t\bytx-setup.exe "/PACKAGE=$v0" -PassThru; $null = $p.Handle
        Push-Button 'ঠিক আছে'; Push-Button 'ইনস্টল করুন'
        Start-Sleep 25; Save-Screen 5-working; $w = Add-Type -PassThru -Name W -Namespace T -MemberDefinition '[DllImport("user32.dll", CharSet=CharSet.Unicode)] public static extern IntPtr FindWindow(string c, string t); [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr h, IntPtr dc, uint flags);'; $bmp = New-Object Drawing.Bitmap 620, 480; $g = [Drawing.Graphics]::FromImage($bmp); $dc = $g.GetHdc(); [void]$w::PrintWindow($w::FindWindow('TWizardForm', 'bytx ইনস্টল'), $dc, 2); $g.ReleaseHdc($dc); $bmp.Save("$logs\working-page.png"); Save-Screen 6-working
        Wait-Log 'bytx is installed'; Start-Sleep 5; Save-Screen 7-finished
        Push-Button 'শেষ করুন'; Start-Sleep 3; Save-Screen 8-opened; [void]$p.WaitForExit(20000); "exit $($p.ExitCode)"; Assert ($p.ExitCode -eq 0) 'exits 0'
        # English.
        $p = Start-Process C:\t\bytx-setup.exe '/LANG=en' -PassThru; Start-Sleep 5; Save-Screen 9-english
        Get-Process *setup* | Stop-Process -Force
        # install.ps1 by hand waits for a key after a failure.
        Remove-Item "$env:TEMP\bytx-install.log"
        $p = Start-Process powershell '-NoProfile -ExecutionPolicy Bypass -File C:\t\install.ps1 -Package bytx-no-such-package-xyz' -PassThru; $null = $p.Handle
        Wait-Log 'was not installed'; Start-Sleep 5; Save-Screen 10-by-hand
        Assert (-not $p.HasExited) 'install.ps1 waits for a key'
        [void](New-Object -ComObject WScript.Shell).AppActivate($p.Id); Start-Sleep 1; [Windows.Forms.SendKeys]::SendWait(' ')
        [void]$p.WaitForExit(10000); Assert ($p.HasExited -and $p.ExitCode -eq 1) 'and then exits 1'
    }
}
