; 32-bit through-carry CL rotates must ignore the source register's upper 32 bits
; and zero-extend the architectural r32 writeback in long mode.

[init.reg]
rcx = 0x6e
r8 = 0x7b7aefd79077a104
r9 = 0x89abcdef12345678
rflags = 0x202

[expect.reg]
rcx = 0x6e
r8 = 0x00000000e841120e
r9 = 0x00000000b3c048d1

--------
clc
rcl r8d, cl
clc
rcr r9d, cl
hlt
