; bytx-setup.exe: the wizard around install.ps1, which does all the work.
; Build with `iscc /O. installer\setup.iss` (Inno Setup 6.7 or later).

[Setup]
AppName=bytx
AppVerName=bytx
AppPublisherURL=https://github.com/hades874/bytx
; Not plain "setup": Windows loads DLLs lying next to a setup.exe, such as in Downloads.
OutputBaseFilename=bytx-setup
WizardStyle=modern
MinVersion=10.0
PrivilegesRequired=lowest
; install.ps1 and the bytx opened at the end inherit this protection, and with it Windows blocks the
; folder link uv puts in front of its Python ("os error 448") for everyone but administrators. It
; guards elevated installers; this one has no extra rights to misuse.
RedirectionGuard=no
; Not x64compatible: Deno, which bytx needs for YouTube, has no Windows build for Arm. Without 64-bit
; mode Windows would start the 32-bit PowerShell, which can't see nvidia-smi.
ArchitecturesAllowed=x64os
ArchitecturesInstallIn64BitMode=x64os
; uv owns the installed files, so there is no folder to choose and nothing here to uninstall.
CreateAppDir=no
Uninstallable=no
DisableReadyPage=yes
; Offer Bangla first even on an English Windows, which is what most users have.
LanguageDetectionMethod=none

[Languages]
Name: "bn"; MessagesFile: "compiler:Default.isl"
Name: "en"; MessagesFile: "compiler:Default.isl"

[LangOptions]
bn.LanguageName=বাংলা
bn.LanguageID=$0845

[Files]
Source: "install.ps1"; Flags: dontcopy

[Tasks]
Name: "ollama"; Description: "{cm:Ollama}"; Flags: unchecked

[Run]
Filename: "{userprograms}\bytx.lnk"; Description: "{cm:OpenNow}"; Flags: postinstall shellexec nowait skipifsilent

; Inno Setup ships no Bangla, so these are the messages this wizard can show.
[Messages]
bn.SelectLanguageTitle=ভাষা / Language
bn.SelectLanguageLabel=কোন ভাষায় ইনস্টল করবেন? / Choose a language:
bn.SetupAppTitle=ইনস্টল
bn.SetupWindowTitle=%1 ইনস্টল
bn.ButtonBack=পেছনে
bn.ButtonNext=ইনস্টল করুন
en.ButtonNext=&Install
bn.ButtonOK=ঠিক আছে
bn.ButtonCancel=বাতিল
bn.ButtonFinish=শেষ করুন
bn.ExitSetupTitle=ইনস্টল বন্ধ করবেন?
bn.ExitSetupMessage=ইনস্টল এখনো শেষ হয়নি। পরে bytx-setup.exe আবার চালিয়ে শেষ করতে পারবেন।%n%nএখন বন্ধ করবেন?
bn.WindowsVersionNotSupported=এই কম্পিউটারে bytx চলবে না। ৬৪-বিট (x64) উইন্ডোজ ১০ বা ১১ লাগবে, ARM প্রসেসরে চলে না।
en.WindowsVersionNotSupported=bytx needs 64-bit (x64) Windows 10 or 11. It does not run on Arm processors.
bn.WizardSelectTasks=bytx ইনস্টল
en.WizardSelectTasks=Install bytx
bn.SelectTasksDesc=ইউটিউব আর ফেসবুক ভিডিওর কথা লেখায় রূপান্তর করুন, নিজের কম্পিউটারেই।
en.SelectTasksDesc=Turn YouTube and Facebook videos into text, on your own computer.
bn.SelectTasksLabel2=প্রায় ৩.৫ GB ডাউনলোড হবে (NVIDIA গ্রাফিক্স কার্ড থাকলে প্রায় ৫ GB)। একটি কালো জানালা খুলবে, কাজ শেষ না হওয়া পর্যন্ত ওটা বন্ধ করবেন না।%n%nনিচের সুবিধাটি না নিলেও ভিডিও থেকে লেখা বানানো আর শব্দ দিয়ে খোঁজা যাবে।
en.SelectTasksLabel2=About 3.5 GB will be downloaded (about 5 GB with an NVIDIA graphics card). A black window will open: don't close it before the work is done.%n%nTranscripts and keyword search work without the extra below.
bn.WizardPreparing=bytx ইনস্টল
en.WizardPreparing=Install bytx
PreparingDesc=
bn.CannotContinue=এই জানালা বন্ধ করতে "বাতিল" চাপুন।
bn.WizardInstalling=bytx ইনস্টল হচ্ছে
bn.InstallingLabel=আর একটু অপেক্ষা করুন।
bn.FinishedHeadingLabel=bytx ইনস্টল হয়েছে
bn.FinishedLabelNoIcons=এখন থেকে ডেস্কটপের bytx আইকনে ডাবল-ক্লিক করলেই bytx খুলবে।
en.FinishedLabelNoIcons=From now on, double-click the bytx icon on your desktop to open bytx.
bn.ClickFinish=এই জানালা বন্ধ করতে "শেষ করুন" চাপুন।

[CustomMessages]
bn.Ollama=প্রশ্নোত্তর আর সারাংশও চাই (আরও প্রায় ৭ GB ডাউনলোড)
en.Ollama=Also enable Q&&A and summaries (about 7 GB more to download)
bn.OpenNow=এখনই bytx খুলুন
en.OpenNow=Open bytx now
bn.Working=bytx আর কথা চেনার মডেল ডাউনলোড হচ্ছে। ইন্টারনেটের গতি অনুযায়ী কয়েক মিনিট থেকে কয়েক ঘণ্টা লাগতে পারে। কম্পিউটার বন্ধ করবেন না।%n%nকালো জানালাটিতে দেখা যাবে কাজ কতদূর এগোল। ওটা বন্ধ করবেন না, কাজ শেষ হলে নিজে থেকেই বন্ধ হবে।
en.Working=Downloading bytx and its speech models. This takes minutes to hours, depending on your internet speed. Keep the computer on.%n%nThe black window shows the progress. Don't close it: it closes by itself when the work is done.
bn.Failed=bytx ইনস্টল করা যায়নি।%n%n১. ইন্টারনেট সংযোগ ঠিক আছে কি না দেখুন।%n২. bytx খোলা থাকলে বন্ধ করুন।%n৩. bytx-setup.exe আবার চালান।%n%nকেন হয়নি তা এই ফাইলে লেখা আছে:%n%1
en.Failed=bytx was not installed.%n%n1. Check your internet connection.%n2. If bytx is open, close it.%n3. Run bytx-setup.exe again.%n%nThis file says what went wrong:%n%1

[Code]
// Not a [Run] entry: Setup ignores their exit codes. Text returned here stops Setup, which shows it
// as the error, and a silent install exits with code 7. /PACKAGE=<wheel> tests an unpublished build.
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Params: String;
  ExitCode: Integer;
begin
  WizardForm.PreparingLabel.Caption := CustomMessage('Working');
  WizardForm.PreparingLabel.Height := WizardForm.PreparingPage.ClientHeight;
  WizardForm.PreparingLabel.Visible := True;

  ExtractTemporaryFile('install.ps1');
  Params := ExpandConstant('-NoProfile -ExecutionPolicy Bypass -File "{tmp}\install.ps1" -NoPause -Package "{param:PACKAGE|bytx-transcribe}"');
  if WizardIsTaskSelected('ollama') then
    Params := Params + ' -WithOllama';
  if not Exec(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'), Params, '', SW_SHOW,
    ewWaitUntilTerminated, ExitCode) or (ExitCode <> 0) then
    Result := FmtMessage(CustomMessage('Failed'), [ExpandConstant('{%TEMP}\bytx-install.log')]);
end;
