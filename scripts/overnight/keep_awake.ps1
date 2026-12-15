# Keeps Windows from sleeping while Echo's overnight run works; stops when the stop file appears.
param([string]$StopFile = (Join-Path $PSScriptRoot "..\..\logs\overnight\awake.stop"))
$k = Add-Type -Name Power -Namespace Echo -PassThru -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
while (-not (Test-Path $StopFile)) {
  $null = $k::SetThreadExecutionState([uint32]2147483649)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
  Start-Sleep 60
}
$null = $k::SetThreadExecutionState([uint32]2147483648)
