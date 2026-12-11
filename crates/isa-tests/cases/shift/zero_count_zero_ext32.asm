; 32-bit shift/rotate/double-shift with a masked count of zero keeps the low
; 32-bit result unchanged, preserves flags, and still performs the architectural
; r32 writeback zero-extension in 64-bit mode. Covers both CL and imm=0 forms.

[init.reg]
rax = 0x1122334455667788
rbx = 0x99aabbccddeeff00
rdx = 0x0123456789abcdef
r8 = 0xfedcba9876543210
r9 = 0x0f1e2d3c4b5a6978
r10 = 0x8877665544332211
r11 = 0x76543210fedcba98
r12 = 0xa5a5a5a55a5a5a5a
r13 = 0x13579bdf2468ace0
r14 = 0x0badf00ddeadbeef
rcx = 0
rflags = 0x8d7

[expect.reg]
rax = 0x0000000055667788
rbx = 0x00000000ddeeff00
rdx = 0x0000000089abcdef
r8 = 0x0000000076543210
r9 = 0x000000004b5a6978
r10 = 0x0000000044332211
r11 = 0x00000000fedcba98
r12 = 0x000000005a5a5a5a
r13 = 0x13579bdf2468ace0
r14 = 0x00000000deadbeef
rcx = 0
rflags = 0x8d7
--------
rol eax, cl
ror ebx, cl
rcl edx, cl
rcr r8d, cl
shl r9d, cl
shr r10d, cl
sar r11d, cl
shld r12d, r13d, cl
shrd r14d, eax, cl
rol eax, 0
ror ebx, 0
rcl edx, 0
rcr r8d, 0
shl r9d, 0
shr r10d, 0
sar r11d, 0
shld r12d, r13d, 0
shrd r14d, eax, 0
hlt
