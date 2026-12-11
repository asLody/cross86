; XGETBV success path on an AVX-enabled profile.
; Covers: xgetbv

[profile]
has avx

[init.reg]
rax = 0x12345678
rdx = 0x89ABCDEF
rcx = 0

[expect.reg]
r8 = 0x7
r9 = 0
r10 = 0x4607

--------
cmp eax, eax
xgetbv
mov r8, rax
mov r9, rdx
lahf
mov r10, rax
hlt
