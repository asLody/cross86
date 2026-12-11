; Covers: lock cmpxchg dword ptr [mem] successful compare preserves full RAX.
; The W-form atomic CAS result must not zero RAX[63:32] on a successful compare
; (x86 leaves the accumulator completely unwritten when ZF=1).

[init.reg]
rax = 0x112233447070c7fd
rcx = 0x4169d7c9c0d84e9a
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = fd c7 70 70

[expect.reg]
rax = 0x112233447070c7fd

[expect.mem]
0x10000000 = 9a 4e d8 c0

--------
lock cmpxchg dword [rdi], ecx
hlt
