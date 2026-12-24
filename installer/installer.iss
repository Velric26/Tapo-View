; Inno Setup script: installs for the current Windows user, without administrator rights.
; Settings, recordings and models are in %LOCALAPPDATA%\TapoView; nothing here touches them.

#define App "Tapo Cameras"
#define Program App + ".exe"
#define Home "https://github.com/Velric26/Tapo-View"
#define Source "..\dist\" + App
#define Version GetStringFileInfo(Source + "\" + Program, "ProductVersion")

[Setup]
AppId=TapoView
AppName={#App}
AppVersion={#Version}
AppVerName={#App} {#Version}
AppPublisher=Velric26
AppPublisherURL={#Home}
AppSupportURL={#Home}/issues
AppUpdatesURL={#Home}/releases/latest
DefaultDirName={autopf}\{#App}
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
DisableProgramGroupPage=yes
UninstallDisplayIcon={app}\{#Program}
SetupIconFile=..\tapoview-lens.ico
WizardStyle=modern
Compression=lzma2
SolidCompression=yes
OutputDir=..\dist
OutputBaseFilename=TapoCamerasSetup-{#Version}

[Tasks]
Name: desktop; Description: "Put a shortcut on the desktop"
Name: startup; Description: "Start when I log on to Windows"; Flags: unchecked

[InstallDelete]
; what an older version had and this one does not
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "{#Source}\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{autoprograms}\{#App}"; Filename: "{app}\{#Program}"
Name: "{autoprograms}\{#App} - find and add cameras"; Filename: "{app}\tapoview.exe"; Parameters: "setup"
Name: "{autodesktop}\{#App}"; Filename: "{app}\{#Program}"; Tasks: desktop
Name: "{autostartup}\{#App}"; Filename: "{app}\{#Program}"; Tasks: startup

[Run]
Filename: "{app}\{#Program}"; Description: "Open {#App}"; Flags: nowait postinstall

[UninstallRun]
Filename: "{app}\tapoview.exe"; Parameters: "stop"; Flags: runhidden; RunOnceId: "stop"

[Code]
// The viewer has to finish its recordings before its files are replaced.
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Code: Integer;
begin
  Result := '';
  if FileExists(ExpandConstant('{app}\tapoview.exe')) then
    if not Exec(ExpandConstant('{app}\tapoview.exe'), 'stop', '', SW_HIDE, ewWaitUntilTerminated, Code) or (Code <> 0) then
      Result := 'Tapo Cameras is still running. Close its window and try again.';
end;
