; Inno Setup script: Windows installer for FP-Match (built by packaging\build_windows.bat).
; Installs per user (no administrator rights needed), adds Start menu + optional desktop shortcut and an uninstaller.
; The user's database (%LOCALAPPDATA%\FP-Match) is never touched by install or uninstall.
#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

[Setup]
AppId={{6C4E6E2B-6B7B-4E5B-9A0D-6B1F5C0E8A11}
AppName=FP-Match
AppVersion={#AppVersion}
AppPublisher=FP-Match
DefaultDirName={autopf}\FP-Match
DefaultGroupName=FP-Match
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir=..\dist
OutputBaseFilename=FP-Match-{#AppVersion}-Windows-Setup
SetupIconFile=..\build\icon.ico
UninstallDisplayIcon={app}\FP-Match.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\dist\FP-Match\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\FP-Match"; Filename: "{app}\FP-Match.exe"
Name: "{group}\Uninstall FP-Match"; Filename: "{uninstallexe}"
Name: "{autodesktop}\FP-Match"; Filename: "{app}\FP-Match.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\FP-Match.exe"; Description: "Start FP-Match"; Flags: nowait postinstall skipifsilent
