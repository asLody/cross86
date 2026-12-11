; Ensure CMPXCHG r/m32, r32 handles the dst==EAX alias correctly.
; Covers: cmpxchg_rm32_r32

[init.reg]
rax = 0xbaf21676663b1bbe
rbp = 0xf2924e0e2710766c

[expect.reg]
r8 = 0x000000002710766c
r9 = 0x1
r10 = 0x00000000b4bfec19
r11 = 0x1
r12 = 0x00000000b4bf4619
--------
cmpxchg eax, ebp
mov r8, rax
xor r9d, r9d
setz r9b

mov rax, 0x4eca50beb4bfec19
cmpxchg eax, eax
mov r10, rax
xor r11d, r11d
setz r11b
lahf
mov r12, rax
hlt
