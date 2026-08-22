; Handler-emulated unaligned LSE operations must retain the original guest
; fault boundary when the destination is not writable.

[init.reg]
rax = 0x1234
rbx = 5
rdi = 0x10000000
rflags = 0x202

[init.map]
0x10000000 = r, 4096

[init.mem]
0x10000000 = 00 00 00 88 77 66 55 44 33 22 11

[expect.fault]
signal = sigsegv
address = 0x10000003
rip = 3

[expect.reg]
rax = 0x1234
rbx = 5
rdi = 0x10000000
rflags = 0x246

[expect.mem]
0x10000000 = 00 00 00 88 77 66 55 44 33 22 11
--------
cmp rax, rax
lock xadd qword [rdi + 3], rbx
