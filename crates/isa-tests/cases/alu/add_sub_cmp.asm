[init.reg]
rax = 100
rbx = 50
rcx = 0xFFFFFFFFFFFFFFFF
rdx = 1
rsi = 200
rdi = 0x10000000
r8 = 0

[init.map]
0x10000000 = rw, 256

[init.mem]
0x10000000 = 0A 00 00 00 00 00 00 00

[expect.reg]
rax = 150
rbx = 0
rcx = 0
rdx = 1
rsi = 200
r8 = 180

[expect.mem]
0x10000020 = 90 01 00 00 00 00 00 00
--------
add rax, rbx
add r8, 180
sub rbx, rbx
add rcx, 1
sub rsi, 0
add r8, [rdi]
sub r8, [rdi]
cmp rdx, 1
mov qword [rdi + 0x20], rsi
add qword [rdi + 0x20], rsi
hlt
