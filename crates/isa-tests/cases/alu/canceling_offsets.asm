[init.reg]
rax = 0x9223456789abcdef
rcx = 0x12345678ffffffff
rdx = 0xfedcba9800000000
r8 = 0xaabbccdd80000001
r9 = 0x123456789abcdef0
r10 = 0x1122334455667788

[expect.reg]
rax = 0x89abcdef
rcx = 0xffffffff
rdx = 0
r8 = 0x80000001
r9 = 0x123456789abcdef0
r10 = 0x1122334455667788

--------
dec eax
inc eax
inc ecx
dec ecx
sub edx, 23
add edx, 23
add r8d, 12
add r8d, 33
sub r8d, 45
add r9w, 4
sub r9w, 4
inc r10
dec r10
xor ebx, ebx
hlt
