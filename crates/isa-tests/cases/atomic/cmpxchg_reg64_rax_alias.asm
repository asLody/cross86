; Ensure CMPXCHG r/m64, r64 handles dst==RAX alias correctly.
; Covers: cmpxchg_rm64_r64

[init.reg]
rax = 0x123456789abcdef0
rbp = 0x0fedcba987654321

[expect.reg]
rax = 0x0fedcba987654321
r8 = 0x0fedcba987654321
r9 = 0x1
--------
cmpxchg rax, rbp
mov r8, rax
xor r9d, r9d
setz r9b
hlt
