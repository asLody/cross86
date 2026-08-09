; BMI/BMI2 scalar coverage on a BMI-enabled virtual profile.
; Covers: vex_andn_r32_r32_rm32, vex_andn_r64_r64_rm64,
;         vex_bzhi_r32_rm32_r32, vex_bzhi_r64_rm64_r64,
;         vex_bextr_r32_rm32_r32, vex_bextr_r64_rm64_r64,
;         vex_shlx_r32_rm32_r32, vex_shlx_r64_rm64_r64,
;         vex_shrx_r32_rm32_r32, vex_shrx_r64_rm64_r64,
;         vex_sarx_r32_rm32_r32, vex_sarx_r64_rm64_r64

[profile]
has bmi1
has bmi2

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = ef cd ab 89 10 32 54 76 10 32 54 76 98 ba dc fe 78 56 34 12 00 00 00 00 f0 de bc 9a 78 56 34 f2

[expect.mem]
0x10000080 = 00 cd a0 80 00 00 00 00
0x10000088 = 80 00 00 00 00 00 00 00
0x10000090 = 00 32 00 76 00 ba 00 fe
0x10000098 = 80 00 00 00 00 00 00 00
0x100000a0 = 00 00 00 00 00 00 00 00
0x100000a8 = 40 00 00 00 00 00 00 00
0x100000b0 = ef cd ab 89 00 00 00 00
0x100000b8 = 81 00 00 00 00 00 00 00
0x100000c0 = 00 00 00 00 00 00 00 00
0x100000c8 = 40 00 00 00 00 00 00 00
0x100000d0 = 10 32 54 76 98 ba dc fe
0x100000d8 = 81 00 00 00 00 00 00 00
0x100000e0 = de 00 00 00 00 00 00 00
0x100000e8 = 00 00 00 00 00 00 00 00
0x100000f0 = 00 00 00 00 00 00 00 00
0x100000f8 = 40 00 00 00 00 00 00 00
0x10000100 = 32 54 00 00 00 00 00 00
0x10000108 = 00 00 00 00 00 00 00 00
0x10000110 = 00 00 00 00 00 00 00 00
0x10000118 = 40 00 00 00 00 00 00 00
0x10000120 = 80 67 45 23 00 00 00 00
0x10000128 = 00 00 00 00 00 00 00 00
0x10000130 = 67 45 23 01 00 00 00 00
0x10000138 = 00 00 00 00 00 00 00 00
0x10000140 = ef cd ab f9 00 00 00 00
0x10000148 = 00 00 00 00 00 00 00 00
0x10000150 = 00 ef cd ab 89 67 45 23
0x10000158 = 00 00 00 00 00 00 00 00
0x10000160 = ef cd ab 89 67 45 23 0f
0x10000168 = 00 00 00 00 00 00 00 00
0x10000170 = ef cd ab 89 67 45 23 ff
0x10000178 = 00 00 00 00 00 00 00 00

--------
mov edx, 0x0f0f00ff
andn r8d, edx, dword [rdi]
lahf
movzx eax, ah
and eax, 0xc1
seto bl
movzx ebx, bl
shl ebx, 1
or eax, ebx
mov [rdi + 0x80], r8
mov [rdi + 0x88], rax

mov rdx, 0x00ff00ff00ff00ff
andn r9, rdx, qword [rdi + 8]
lahf
movzx eax, ah
and eax, 0xc1
seto bl
movzx ebx, bl
shl ebx, 1
or eax, ebx
mov [rdi + 0x90], r9
mov [rdi + 0x98], rax

mov ecx, 0
bzhi r10d, dword [rdi], ecx
lahf
movzx eax, ah
and eax, 0xc1
seto bl
movzx ebx, bl
shl ebx, 1
or eax, ebx
mov [rdi + 0xa0], r10
mov [rdi + 0xa8], rax

mov ecx, 32
bzhi r11d, dword [rdi], ecx
lahf
movzx eax, ah
and eax, 0xc1
seto bl
movzx ebx, bl
shl ebx, 1
or eax, ebx
mov [rdi + 0xb0], r11
mov [rdi + 0xb8], rax

mov rcx, 4
bzhi r12, qword [rdi + 8], rcx
lahf
movzx eax, ah
and eax, 0xc1
seto bl
movzx ebx, bl
shl ebx, 1
or eax, ebx
mov [rdi + 0xc0], r12
mov [rdi + 0xc8], rax

mov rcx, 64
bzhi r13, qword [rdi + 8], rcx
lahf
movzx eax, ah
and eax, 0xc1
seto bl
movzx ebx, bl
shl ebx, 1
or eax, ebx
mov [rdi + 0xd0], r13
mov [rdi + 0xd8], rax

mov ecx, 0x0804
bextr r14d, dword [rdi], ecx
lahf
movzx eax, ah
and eax, 0x41
seto bl
movzx ebx, bl
shl ebx, 1
or eax, ebx
mov [rdi + 0xe0], r14
mov [rdi + 0xe8], rax

mov ecx, dword [rdi]
mov edx, 0x4020
bextr ecx, ecx, edx
lahf
movzx eax, ah
and eax, 0x41
seto bl
movzx ebx, bl
shl ebx, 1
or eax, ebx
mov [rdi + 0xf0], rcx
mov [rdi + 0xf8], rax

mov ecx, 0x1008
bextr r15, qword [rdi + 8], rcx
lahf
movzx eax, ah
and eax, 0x41
seto bl
movzx ebx, bl
shl ebx, 1
or eax, ebx
mov [rdi + 0x100], r15
mov [rdi + 0x108], rax

mov rax, qword [rdi + 8]
mov edx, 0x4040
bextr rax, rax, rdx
mov r11, rax
lahf
movzx ecx, ah
and ecx, 0x41
seto bl
movzx ebx, bl
shl ebx, 1
or ecx, ebx
mov [rdi + 0x110], r11
mov [rdi + 0x118], rcx

mov eax, 5
cmp eax, 7
pushfq
pop rax
mov ecx, 4
shlx ecx, dword [rdi + 16], ecx
pushfq
pop rbx
xor rbx, rax
mov [rdi + 0x120], rcx
mov [rdi + 0x128], rbx

mov eax, 5
cmp eax, 7
pushfq
pop rax
mov ecx, 36
shrx edx, dword [rdi + 16], ecx
pushfq
pop rbx
xor rbx, rax
mov [rdi + 0x130], rdx
mov [rdi + 0x138], rbx

mov eax, 5
cmp eax, 7
pushfq
pop rax
mov ecx, 36
sarx esi, dword [rdi + 24], ecx
pushfq
pop rbx
xor rbx, rax
mov [rdi + 0x140], rsi
mov [rdi + 0x148], rbx

mov eax, 5
cmp eax, 7
pushfq
pop rax
mov ecx, 4
shlx r8, qword [rdi + 24], rcx
pushfq
pop rbx
xor rbx, rax
mov [rdi + 0x150], r8
mov [rdi + 0x158], rbx

mov eax, 5
cmp eax, 7
pushfq
pop rax
mov ecx, 68
shrx r9, qword [rdi + 24], rcx
pushfq
pop rbx
xor rbx, rax
mov [rdi + 0x160], r9
mov [rdi + 0x168], rbx

mov eax, 5
cmp eax, 7
pushfq
pop rax
mov ecx, 68
sarx r10, qword [rdi + 24], rcx
pushfq
pop rbx
xor rbx, rax
mov [rdi + 0x170], r10
mov [rdi + 0x178], rbx
hlt
