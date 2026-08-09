; Covers BMI1 bit-lowering ops:
;   vex_blsi_r32_rm32, vex_blsi_r64_rm64,
;   vex_blsmsk_r32_rm32, vex_blsmsk_r64_rm64,
;   vex_blsr_r32_rm32, vex_blsr_r64_rm64

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
; 64-bit source with only the top bit set.
0x10000020 = 00 00 00 00 00 00 00 80

[expect.reg]
rcx = 0x0000000000000000
rdx = 0x00000000FFFFFFFF
r8  = 0x8000000000000000
r9  = 0xFFFFFFFFFFFFFFFF
r10 = 0x0000000000000000
r11 = 0x0000000000000000

[expect.mem]
; blsi ecx, eax with eax = 0
0x10000000 = 00 01 00 00
; blsmsk edx, eax with eax = 0
0x10000004 = 01 00 01 00
; blsr r11d, eax with eax = 0
0x10000008 = 01 01 00 00
; blsi r8, [rdi+0x20] with src = 0x8000_0000_0000_0000
0x1000000C = 01 00 01 00
; blsmsk r9, [rdi+0x20]
0x10000010 = 00 00 01 00
; blsr r10, [rdi+0x20]
0x10000014 = 00 01 00 00

--------
xor eax, eax
blsi ecx, eax
setc byte [rdi + 0x00]
setz byte [rdi + 0x01]
sets byte [rdi + 0x02]
seto byte [rdi + 0x03]

blsmsk edx, eax
setc byte [rdi + 0x04]
setz byte [rdi + 0x05]
sets byte [rdi + 0x06]
seto byte [rdi + 0x07]

blsr r11d, eax
setc byte [rdi + 0x08]
setz byte [rdi + 0x09]
sets byte [rdi + 0x0A]
seto byte [rdi + 0x0B]

blsi r8, [rdi + 0x20]
setc byte [rdi + 0x0C]
setz byte [rdi + 0x0D]
sets byte [rdi + 0x0E]
seto byte [rdi + 0x0F]

blsmsk r9, [rdi + 0x20]
setc byte [rdi + 0x10]
setz byte [rdi + 0x11]
sets byte [rdi + 0x12]
seto byte [rdi + 0x13]

blsr r10, [rdi + 0x20]
setc byte [rdi + 0x14]
setz byte [rdi + 0x15]
sets byte [rdi + 0x16]
seto byte [rdi + 0x17]

hlt
