; Ensure SHLD/SHRD CL forms snapshot the source when src == dst.
; Covers: shld_rm32_r32_cl, shrd_rm32_r32_cl, shld_rm64_r64_cl, shrd_rm64_r64_cl

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[expect.reg]
rdi = 0x10000000

[expect.mem]
0x10000000 = 03 cd 7b f0 01 00 01 01
0x10000008 = cd 7b f0 03 00 00 00 00
0x10000010 = e0 bd 79 35 f1 ac 68 24 00 00 00 00
0x10000020 = e6 d5 c4 b3 a2 91 80 f7 01 00 01 00
--------
mov ecx, 3
mov r13d, 0x7e0f79a0
shld r13d, r13d, cl
mov dword [rdi + 0], r13d
setc byte [rdi + 4]
setz byte [rdi + 5]
sets byte [rdi + 6]
setp byte [rdi + 7]

mov ecx, 5
mov r12d, 0x7e0f79a0
shrd r12d, r12d, cl
mov dword [rdi + 8], r12d
setc byte [rdi + 12]
setz byte [rdi + 13]
sets byte [rdi + 14]
setp byte [rdi + 15]

mov ecx, 5
mov r10, 0x0123456789abcdef
shld r10, r10, cl
mov qword [rdi + 16], r10
setc byte [rdi + 24]
setz byte [rdi + 25]
sets byte [rdi + 26]
setp byte [rdi + 27]

mov ecx, 9
mov r11, 0x0123456789abcdef
shrd r11, r11, cl
mov qword [rdi + 32], r11
setc byte [rdi + 40]
setz byte [rdi + 41]
sets byte [rdi + 42]
setp byte [rdi + 43]

hlt
