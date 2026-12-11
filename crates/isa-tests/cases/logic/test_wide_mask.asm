; Wide test masks above the low byte must compare against the full operand.
; The flag publication for a 32/64-bit and/test descends from a demoted
; flag-setting and whose discarded result leaves a zero aux word; a later
; narrow zero-compare conversion then misread the width as I8 and tested
; only the low byte, losing every mask bit above bit 7.
;
; Covers: test_r32_imm32 (bit 9), test_r16_imm16 (bit 12),
;         and_r32_imm32 with result alive, test over block boundaries.

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000200 =
  ef ff ff ff ff ff ff ff 00 00 00 00 00 00 00 00
  00 00 00 00 00 00 00 00 00 00 00 00 20 00 00 00

[expect.mem]
0x10000000 = 01 01 01 01 01
--------
mov rdx, 0x10000200
mov ecx, [rdx]
mov esi, ecx
not esi
and esi, 0x128
je L1
mov byte [rdi], 9
L1:
test byte [rdx+0x1c], 0x20
je L2
mov byte [rdi], 1
L2:
mov esi, [rdx+4]
test esi, 0x200
je L3
mov byte [rdi+1], 1
L3:
mov edx, ecx
not edx
and edx, 0xc0000000
je L4
mov byte [rdi+2], 9
L4:
mov byte [rdi+2], 1
mov si, 0x1000
test si, 0x1000
je L5
mov byte [rdi+3], 1
L5:
mov ebx, 0xf0f0f0f0
and ebx, 0x0f0f0f0f
test bl, 0x80
je L6
mov byte [rdi+4], 9
L6:
mov byte [rdi+4], 1
hlt
