; Inno Setup 6 script for shipping Aurora Defender as a single Windows installer
; Compile with: "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" installer\Aurora.iss

#define MyAppName "Aurora Defender"
#ifndef MyAppVersion
  #define MyAppVersion "2.0.1"
#endif
#define MyAppPublisher "Aurora-ML"
#define MyAppExeName "Aurora.exe"
#define MyAppCliName "aurora-cli.exe"

[Setup]
AppId={{8D6D4E52-3C2A-4F6B-9B7A-7E21F04C2026}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={localappdata}\Programs\Aurora
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=Aurora-Setup-{#MyAppVersion}
SetupIconFile=aurora.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
ChangesEnvironment=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &Desktop shortcut"; GroupDescription: "Additional shortcuts:"
Name: "autostart"; Description: "Start Aurora minimized in System Tray on Windows login"; GroupDescription: "Background protection:"; Flags: checkedonce
Name: "addpath"; Description: "Add Aurora CLI (aurora-cli.exe) to your user PATH"; GroupDescription: "Command-line access:"; Flags: checkedonce

[Files]
Source: "..\dist\Aurora\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\{#MyAppExeName}"
Name: "{group}\Aurora-4B Assistant"; Filename: "{app}\{#MyAppExeName}"; Parameters: "--tab assistant"; IconFilename: "{app}\{#MyAppExeName}"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "AuroraDefender"; ValueData: """{app}\{#MyAppExeName}"" --tray-only"; Flags: uninsdeletevalue; Tasks: autostart

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent

[UninstallRun]
Filename: "{app}\{#MyAppCliName}"; Parameters: "stop"; Flags: runhidden; RunOnceId: "StopAuroraEngine"

[Code]
procedure CurStepChanged(CurStep: TSetupStep);
var
  OldPath, AppDir: string;
begin
  if (CurStep = ssPostInstall) and WizardIsTaskSelected('addpath') then
  begin
    AppDir := ExpandConstant('{app}');
    if not RegQueryStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', OldPath) then
      OldPath := '';
    if Pos(Lowercase(AppDir), Lowercase(OldPath)) = 0 then
    begin
      if (OldPath <> '') and (OldPath[Length(OldPath)] <> ';') then
        OldPath := OldPath + ';';
      RegWriteExpandStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', OldPath + AppDir);
    end;
  end;
end;
