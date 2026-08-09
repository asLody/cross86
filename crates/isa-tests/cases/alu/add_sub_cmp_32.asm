[init.reg]
rax = 100
rbx = 50
rcx = 0xFFFFFFFF
rdx = 0x0F0F0F0F
rsi = 200
rdi = 0x10000000
r8 = 0

[init.map]
0x10000000 = rw, 256

[init.mem]
0x10000000 = 0A 00 00 00

[expect.reg]
rax = 150
rbx = 0
rcx = 0
rdx = 0x0F0F0F0F
rsi = 200
r8 = 180

[expect.mem]
0x10000020 = 90 01 00 00
--------
add eax, ebx
add r8d, 180
sub ebx, ebx
add ecx, 1
sub esi, 0
add r8d, [rdi]
sub r8d, [rdi]
cmp edx, 1
mov dword [rdi + 0x20], esi
add dword [rdi + 0x20], esi
hlt
