; Test SYSCALL writes R11 = RFLAGS.
; Set known flags via CMP, then SYSCALL and verify R11 contains the
; reconstructed RFLAGS value.

[init.reg]
rax = 5
rbx = 3
rflags = 0x202

@exit syscall

[expect.reg]
; RCX = next_rip = 0x200000 + 3 (cmp rax,rbx) + 2 (syscall) = 0x200005
rcx = 0x200005
; CMP 5,3: result=2, CF=0,ZF=0,SF=0,OF=0,PF=0,AF=0 → rflags=0x202
r11 = 0x202
--------
cmp rax, rbx
syscall
