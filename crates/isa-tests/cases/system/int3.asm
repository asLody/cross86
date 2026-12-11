; Test INT 3 (software breakpoint, opcode 0xCC).
; INT 3 exits with ExitTag::Trap and SynchronousFault{signal=SIGTRAP, trap=TRAP_BP}.
; Covers: int3, int_imm8 (vector=3)

[init.reg]
rax = 0x1234
rbx = 0x5678

@fault sigtrap
@check_all
--------
int3
