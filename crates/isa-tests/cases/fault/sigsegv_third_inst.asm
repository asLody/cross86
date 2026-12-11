; Fault on the 3rd instruction of a 3-instruction block.
; Verifies GPRs reflect exactly two completed instructions.

[init.reg]
rax = 0x10
rbx = 0x20
rcx = 0
rdx = 0x30

[expect.fault]
signal = sigsegv
address = 0x30
rip = 6

[expect.reg]
rax = 0x20
rbx = 0x20
rcx = 0x20
rdx = 0x30
--------
mov rax, rbx
mov rcx, rax
mov [rdx], rax
