; MOVSD/VMOVSD memory loads replace the whole architectural XMM value:
; the loaded scalar fills the low lane and the rest of XMM is zero.

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 =
  11 22 33 44 55 66 77 88 99 aa bb cc dd ee ff 10
  5f 57 b9 15 50 66 00 58 22 33 44 55 66 77 88 99

[expect.mem]
0x10000040 =
  5f 57 b9 15 50 66 00 58 00 00 00 00 00 00 00 00
  5f 57 b9 15 50 66 00 58 00 00 00 00 00 00 00 00

--------
vmovdqu xmm4, [rdi]
movsd xmm4, [rdi + 0x10]
vmovdqu [rdi + 0x40], xmm4

vmovdqu xmm4, [rdi]
vmovsd xmm4, qword [rdi + 0x10]
vmovdqu [rdi + 0x50], xmm4
hlt
