; RDRAND/RDSEED report architectural failure when AArch64 has no FEAT_RNDR.

@exit trap

[init.reg]
rax = 0x123456789abcdef0
rcx = 0xffffffffffffffff
rdx = 0xffffffffffffffff
r8 = 0xffffffffffffffff
r9 = 0
r10 = 0
r11 = 0
r12 = 0
r13 = 0
r14 = 0
r15 = 0

[expect.reg]
rax = 0x123456789abcdef0
rcx = 0x0000000000000000
rdx = 0x0000000000000000
r8 = 0x0000000000000000
r9 = 0x0000000000000000
r10 = 0x0000000000000000
r11 = 0x0000000000000001
r12 = 0x0000000000000000
r13 = 0x0000000000000000
r14 = 0x0000000000000000
r15 = 0x0000000000000000

--------
mov rax, 0x123456789abcdef0
cmp rax, rax
rdrand ecx
setc r12b
setz r13b
seto r14b
sets r15b
setp r10b
seta r11b

rdrand rdx
rdseed r8
setc r9b

hlt
