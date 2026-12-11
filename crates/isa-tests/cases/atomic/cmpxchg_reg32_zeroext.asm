; Covers: cmpxchg_rm32_r32 failed accumulator takes zero-extended observed value while dst keeps full 64-bit register.

[init.reg]
rax = 0xb394d935ff7af6eb
rcx = 0x80faecfe061996b9
rdx = 0x16ff7c08df164b59
rflags = 0x207

[expect.reg]
r8  = 0x00000000df164b59
r9  = 0x16ff7c08df164b59
r10 = 0x00000000df160259
--------
cmpxchg edx, ecx
mov r8, rax
mov r9, rdx
lahf
mov r10, rax
hlt
