; Test INT1 / ICEBP (opcode 0xF1).
; INT1 exits with ExitTag::Trap and raises #DB.

[expect.fault]
signal = sigtrap
trap = db
si_code = 1
error_code = 0
rip = 0

--------
int1
