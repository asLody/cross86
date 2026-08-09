; Test SYSCALL instruction.
; SYSCALL saves next_rip into RCX (per x86-64 ABI) and exits with ExitTag::Syscall.
; Covers: syscall

[init.reg]
rax = 60
rdi = 0

@exit syscall
@check_all

[expect.reg]
; RCX <- next_rip = DEFAULT_GUEST_RIP (0x200000) + sizeof(syscall) (2) = 0x200002
rcx = 0x200002
--------
syscall
