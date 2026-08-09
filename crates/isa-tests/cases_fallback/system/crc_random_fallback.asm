; Fallback-only coverage for helper-backed CRC32 and RDRAND/RDSEED paths.

@exit trap

[init.reg]
rax = 0
rcx = 0xffffffffffffffff
rdx = 0xffffffffffffffff
r8 = 0
r9 = 0
r10 = 0
r11 = 0
r12 = 0
r13 = 0
r14 = 0
r15 = 0

[expect.reg]
rax = 0x123456789abcdef0
rcx = 0x00000000dc732cb1
rdx = 0x0000000066ed5561
r8 = 0x4c92399b991674e9
r9 = 0xb8fffc00077af2d9
r10 = 0x00000000796ab9a9
r11 = 0x00000000207e8d83
r12 = 0x0000000000000001
r13 = 0x0000000000000000
r14 = 0x0000000000000001
r15 = 0x0000000000000000

--------
mov eax, 0x01234567
cmp eax, 0x11234568
mov r10d, 0x89abcdef
crc32 r10d, eax
setc r12b
setz r13b

mov rax, 0x0123456789abcdef
mov r11, 0x0000000089abcdef
cmp r11d, r11d
crc32 r11, rax
setz r14b
setc r15b

mov rax, 0x123456789abcdef0
rdrand ecx
rdrand edx
rdseed r8
rdseed r9

hlt
