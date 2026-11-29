; Inno Setup script: Windows installer for MarkHunter (built by packaging\build_windows.bat).
; Installs per user (no administrator rights needed), adds Start menu + optional desktop shortcut and an uninstaller.
; The user's database (%LOCALAPPDATA%\MarkHunter) is never touched by install or uninstall.
#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

[Setup]
AppId={{6C4E6E2B-6B7B-4E5B-9A0D-6B1F5C0E8A11}
AppName=MarkHunter
AppVersion={#AppVersion}
AppPublisher=MarkHunter
DefaultDirName={autopf}\MarkHunter
DefaultGroupName=MarkHunter
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir=..\dist
OutputBaseFilename=MarkHunter-{#AppVersion}-Windows-Setup
SetupIconFile=..\build\icon.ico
UninstallDisplayIcon={app}\MarkHunter.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\dist\MarkHunter\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\MarkHunter"; Filename: "{app}\MarkHunter.exe"
Name: "{group}\Uninstall MarkHunter"; Filename: "{uninstallexe}"
Name: "{autodesktop}\MarkHunter"; Filename: "{app}\MarkHunter.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\MarkHunter.exe"; Description: "Start MarkHunter"; Flags: nowait postinstall skipifsilent
