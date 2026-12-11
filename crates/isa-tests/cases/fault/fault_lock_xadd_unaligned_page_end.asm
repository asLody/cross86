; A split-page unaligned LOCK operand must report the missing second page at
; the original x86 instruction, not a host fault inside handler emulation.

[init.reg]
rax = 0x1234
rbx = 5
rdi = 0x10000ffc
rflags = 0x202

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000ffc = 88 77 66 55

[expect.fault]
signal = sigsegv
address = 0x10001000
rip = 3

[expect.reg]
rax = 0x1234
rbx = 5
rdi = 0x10000ffc
rflags = 0x246

[expect.mem]
0x10000ffc = 88 77 66 55
--------
cmp rax, rax
lock xadd qword [rdi], rbx
