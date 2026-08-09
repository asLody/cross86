; Covers BMI2 RORX ops:
;   vex_rorx_r32_rm32_imm8, vex_rorx_r64_rm64_imm8

[profile]
has bmi2

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = ef cd ab 89 67 45 23 01 ef cd ab 89

[expect.mem]
0x10000040 = 00 00 00 00 00 00 00 80
0x10000048 = 00 00 00 00 00 00 00 00
0x10000050 = de bc 9a 78 56 34 12 f0
0x10000058 = 00 00 00 00 00 00 00 00
0x10000060 = ef cd ab 89 67 45 23 01
0x10000068 = 00 00 00 00 00 00 00 00
0x10000070 = 00 00 00 80 00 00 00 00
0x10000078 = 00 00 00 00 00 00 00 00
0x10000080 = de bc 9a f8 00 00 00 00
0x10000088 = 00 00 00 00 00 00 00 00
0x10000090 = 48 47 46 45 00 00 00 00
0x10000098 = 00 00 00 00 00 00 00 00
0x100000a0 = a4 23 a3 22 00 00 00 00
0x100000a8 = 00 00 00 00 00 00 00 00

--------
mov eax, 5
cmp eax, 7
pushfq
pop rbx
mov rax, 1
rorx rax, rax, 1
pushfq
pop rcx
xor rcx, rbx
mov [rdi + 0x40], rax
mov [rdi + 0x48], rcx

mov eax, 5
cmp eax, 7
pushfq
pop rbx
rorx rcx, qword [rdi + 0x0], 4
pushfq
pop rdx
xor rdx, rbx
mov [rdi + 0x50], rcx
mov [rdi + 0x58], rdx

mov eax, 5
cmp eax, 7
pushfq
pop rbx
mov rdx, 0x0123456789abcdef
rorx rdx, rdx, 64
pushfq
pop rcx
xor rcx, rbx
mov [rdi + 0x60], rdx
mov [rdi + 0x68], rcx

mov eax, 5
cmp eax, 7
pushfq
pop rbx
mov r8, 0xffffffff00000001
rorx r8d, r8d, 1
pushfq
pop rcx
xor rcx, rbx
mov [rdi + 0x70], r8
mov [rdi + 0x78], rcx

mov eax, 5
cmp eax, 7
pushfq
pop rbx
rorx r9d, dword [rdi + 0x8], 4
pushfq
pop rcx
xor rcx, rbx
mov [rdi + 0x80], r9
mov [rdi + 0x88], rcx

mov eax, 5
cmp eax, 7
pushfq
pop rbx
mov r10, 0x4142434445464748
rorx r10d, r10d, 0xe0
pushfq
pop rcx
xor rcx, rbx
mov [rdi + 0x90], r10
mov [rdi + 0x98], rcx

mov eax, 5
cmp eax, 7
pushfq
pop rbx
mov r11, 0x4142434445464748
rorx r11d, r11d, 0xe1
pushfq
pop rcx
xor rcx, rbx
mov [rdi + 0xa0], r11
mov [rdi + 0xa8], rcx

hlt
