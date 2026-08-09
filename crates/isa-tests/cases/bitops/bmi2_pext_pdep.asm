; Covers BMI2 bit deposit/extract ops:
;   vex_pext_r32_r32_rm32, vex_pext_r64_r64_rm64,
;   vex_pdep_r32_r32_rm32, vex_pdep_r64_r64_rm64

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000020 = 66 00 00 00
0x10000028 = 01 01 01 01 01 01 01 01

[expect.reg]
rcx = 0x000000000000000A
rdx = 0x0000000000000046
r8  = 0x00000000000000A5
r9  = 0x0100010000010001

[expect.mem]
; flags after each op stay at CF=1,ZF=1,SF=0,OF=0 from the pre-seeded state
0x10000000 = 01 01 00 00
0x10000004 = 01 01 00 00
0x10000008 = 01 01 00 00
0x1000000C = 01 01 00 00

--------
mov eax, 0x000000D4
mov ebx, 0x0000000B
mov r10, 0x0100010000010001
mov r11, 0x00000000000000A5

cmp rsi, rsi
stc
pext ecx, eax, [rdi + 0x20]
setc byte [rdi + 0x00]
setz byte [rdi + 0x01]
sets byte [rdi + 0x02]
seto byte [rdi + 0x03]

cmp rsi, rsi
stc
pdep edx, ebx, [rdi + 0x20]
setc byte [rdi + 0x04]
setz byte [rdi + 0x05]
sets byte [rdi + 0x06]
seto byte [rdi + 0x07]

cmp rsi, rsi
stc
pext r8, r10, [rdi + 0x28]
setc byte [rdi + 0x08]
setz byte [rdi + 0x09]
sets byte [rdi + 0x0A]
seto byte [rdi + 0x0B]

cmp rsi, rsi
stc
pdep r9, r11, [rdi + 0x28]
setc byte [rdi + 0x0C]
setz byte [rdi + 0x0D]
sets byte [rdi + 0x0E]
seto byte [rdi + 0x0F]

hlt
