; Covers BMI2 MULX ops:
;   vex_mulx_r32_r32_rm32, vex_mulx_r64_r64_rm64

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000020 = 44 44 33 33 22 22 11 11

[expect.mem]
; flags after each op stay at CF=1,ZF=1,SF=0,OF=0 from the pre-seeded state
0x10000000 = 01 01 00 00
0x10000004 = 01 01 00 00
0x10000008 = 01 01 00 00
0x1000000C = 01 01 00 00
0x10000010 = 01 01 00 00

0x10000040 = 4E EA 00 0B
0x10000044 = 80 20 2D 24
0x10000048 = 37 78 A2 3F
0x1000004C = F0 8C 61 E5
0x10000050 = 46 C6 25 52 1A 6B 13 00
0x10000058 = 7C 2F F3 D7 10 AF E5 C5
0x10000060 = 30 30 20 20 10 10 00 00
0x10000068 = 1F E8 54 B8 DE FE 00 00
0x10000070 = 40 C8 80 6F 7E B1 F4 49

--------
mov edx, 0x12345678
mov eax, 0x9ABCDEF0
cmp rsi, rsi
stc
mulx ecx, ebx, eax
setc byte [rdi + 0x00]
setz byte [rdi + 0x01]
sets byte [rdi + 0x02]
seto byte [rdi + 0x03]
mov dword [rdi + 0x40], ecx
mov dword [rdi + 0x44], ebx

mov edx, 0x89ABCDEF
mov eax, 0x76543210
cmp rsi, rsi
stc
mulx edx, eax, eax
setc byte [rdi + 0x04]
setz byte [rdi + 0x05]
sets byte [rdi + 0x06]
seto byte [rdi + 0x07]
mov dword [rdi + 0x48], edx
mov dword [rdi + 0x4C], eax

mov rdx, 0x0123456789ABCDEF
cmp rsi, rsi
stc
mulx r8, r9, [rdi + 0x20]
setc byte [rdi + 0x08]
setz byte [rdi + 0x09]
sets byte [rdi + 0x0A]
seto byte [rdi + 0x0B]
mov qword [rdi + 0x50], r8
mov qword [rdi + 0x58], r9

mov rdx, 0x0101010101010101
mov rcx, 0x0010001000100010
cmp rsi, rsi
stc
mulx r10, r10, rcx
setc byte [rdi + 0x0C]
setz byte [rdi + 0x0D]
sets byte [rdi + 0x0E]
seto byte [rdi + 0x0F]
mov qword [rdi + 0x60], r10

mov rdx, 0xFEDCBA9876543210
mov rcx, 0x0001000200030004
cmp rsi, rsi
stc
mulx rdx, rcx, rcx
setc byte [rdi + 0x10]
setz byte [rdi + 0x11]
sets byte [rdi + 0x12]
seto byte [rdi + 0x13]
mov qword [rdi + 0x68], rdx
mov qword [rdi + 0x70], rcx

hlt
