#define MyAppName "超清工坊"
#define MyAppVersion "1.7.20"
#define MyAppPublisher "VOSR2 Studio"
#define MyAppExeName "UHDStudio.exe"

[Setup]
AppId={{A6D1B1FA-6C28-4A36-9C65-7DCB9D2C2E71}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
VersionInfoVersion=1.7.20.0
VersionInfoProductName={#MyAppName}
VersionInfoDescription={#MyAppName} 安装程序
DefaultDirName={localappdata}\Programs\UHDStudio
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
UsePreviousGroup=no
DisableWelcomePage=no
PrivilegesRequired=lowest
OutputDir=..\release
OutputBaseFilename=VOSR2Studio-Setup-1.7.20
SetupIconFile=..\assets\app.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
CloseApplications=yes
RestartApplications=no
SetupLogging=yes

[Languages]
Name: "chinesesimplified"; MessagesFile: "ChineseSimplified.isl"

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式"; GroupDescription: "附加任务："; Flags: unchecked

[InstallDelete]
; 1.7.11 及更早版本的旧软件名快捷方式，升级后清理，只保留「超清工坊」
Type: filesandordirs; Name: "{autoprograms}\VOSR2 超清工坊"
Type: files; Name: "{autodesktop}\VOSR2 超清工坊.lnk"

[Files]
Source: "..\dist\UHDStudio\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"
Name: "{group}\使用说明"; Filename: "{app}\README.md"
Name: "{group}\卸载 {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "启动 {#MyAppName}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\_internal\__pycache__"
Type: filesandordirs; Name: "{app}\cuda_runtime"
Type: filesandordirs; Name: "{app}\.cuda_download"
