; REP STOSB destination runs off the mapped page: the faulting store must not
; advance RCX/RDI beyond the last successfully written byte.

[profile]
tso_mode = relaxed

[init.map]
0x10000000 = rw, 4096

[init.reg]
rax = 0xa5
rdi = 0x10000fe0
rcx = 64

[expect.fault]
signal = sigsegv
address = 0x10001000

[expect.reg]
rdi = 0x10001000
rcx = 32

[expect.mem]
0x10000fe0 = a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5
0x10000ff0 = a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5
--------
cld
rep stosb
