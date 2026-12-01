# Keep Windows from idle-sleeping while a long run goes. Changes no settings: a closed lid or Sleep still sleeps.
# Started by run_final_galaxy.sh, which stops it when the run ends.
$api = Add-Type -PassThru -Name Power -Namespace KeepAwake -MemberDefinition @'
[DllImport("kernel32.dll")]
public static extern uint SetThreadExecutionState(uint flags);
'@
while ($true) {
    # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    [void]$api::SetThreadExecutionState([uint32]"0x80000001")
    Start-Sleep -Seconds 60
}
