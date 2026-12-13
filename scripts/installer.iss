; Inno Setup 6.3+ Unicode. Compile after building the standalone app.
[Setup]
AppId=PrairieKing.Desktop
AppName=Prairie King
AppVersion=1.0
DefaultDirName={localappdata}\Programs\PrairieKing
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=PrairieKing-Setup-x64
WizardStyle=modern
UninstallDisplayIcon={app}\PrairieKing.exe

[Files]
Source: "..\dist\PrairieKing.exe"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{userprograms}\Prairie King"; Filename: "{app}\PrairieKing.exe"

[Run]
Filename: "{app}\PrairieKing.exe"; Description: "启动 Prairie King"; Flags: nowait postinstall unchecked skipifsilent

[Code]
function HasRuntime(): Boolean;
var
  Installed: Cardinal;
begin
  Result := RegQueryDWordValue(HKLM64, 'SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64',
    'Installed', Installed) and (Installed = 1);
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Code: Integer;
  Verify: String;
begin
  Result := '';
  if HasRuntime() then exit;
  Result := '需要 Microsoft Visual C++ x64 运行库。请安装后重试。';
  if WizardSilent() then exit;
  if MsgBox('未检测到 VC++ x64 运行库。是否从微软下载并启动官方安装程序？可能需要管理员确认。',
    mbConfirmation, MB_YESNO) <> IDYES then exit;
  try
    DownloadTemporaryFile('https://aka.ms/vc14/vc_redist.x64.exe', 'vc_redist.x64.exe', '', nil);
    Verify := '-NoProfile -NonInteractive -Command "$s = Get-AuthenticodeSignature -LiteralPath .\vc_redist.x64.exe; ' +
      'if ($s.Status -ne ''Valid'' -or $s.SignerCertificate.Subject -notmatch ''(^|, )O=Microsoft Corporation(,|$)'') {exit 1}; exit 0"';
    if not Exec(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'), Verify,
      ExpandConstant('{tmp}'), SW_HIDE, ewWaitUntilTerminated, Code) or (Code <> 0) then begin
      Result := '无法验证微软数字签名，已停止安装。';
      exit;
    end;
    if not ShellExec('open', ExpandConstant('{tmp}\vc_redist.x64.exe'), '/install /norestart',
      '', SW_SHOW, ewWaitUntilTerminated, Code) then exit;
    if Code = 3010 then NeedsRestart := True;
    if HasRuntime() then Result := '';
  except
    Result := GetExceptionMessage();
  end;
end;
