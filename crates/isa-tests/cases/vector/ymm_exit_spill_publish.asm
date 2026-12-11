; Exit-state publication must keep every spilled YMM high half distinct.
; Twelve vmovdqu loads leave twelve YmmHigh values live at the conditional
; branch exit; they exceed the eight allocatable vector registers, so several
; are spill-reloaded when the exit publishes them to memory-backed state.
; A reload that aliases one scratch register across two spilled values stores
; the last-reloaded value into both state slots, and the store block below
; then writes the wrong high halves to memory.
;
; block_limit=1 forces every branch target to be a unit exit so the producer
; block publishes its full YMM state through the exit stubs.
;
; Covers: vmovdqu_ymm_m256, vmovdqu_m256_ymm, dec_r32, jz_rel8_64

@block_budget 16,1

[init.reg]
rdi = 0x10000000
rcx = 1

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 =
  10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10
  a0 a0 a0 a0 a0 a0 a0 a0 a0 a0 a0 a0 a0 a0 a0 a0
0x10000020 =
  11 11 11 11 11 11 11 11 11 11 11 11 11 11 11 11
  a1 a1 a1 a1 a1 a1 a1 a1 a1 a1 a1 a1 a1 a1 a1 a1
0x10000040 =
  12 12 12 12 12 12 12 12 12 12 12 12 12 12 12 12
  a2 a2 a2 a2 a2 a2 a2 a2 a2 a2 a2 a2 a2 a2 a2 a2
0x10000060 =
  13 13 13 13 13 13 13 13 13 13 13 13 13 13 13 13
  a3 a3 a3 a3 a3 a3 a3 a3 a3 a3 a3 a3 a3 a3 a3 a3
0x10000080 =
  14 14 14 14 14 14 14 14 14 14 14 14 14 14 14 14
  a4 a4 a4 a4 a4 a4 a4 a4 a4 a4 a4 a4 a4 a4 a4 a4
0x100000a0 =
  15 15 15 15 15 15 15 15 15 15 15 15 15 15 15 15
  a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5
0x100000c0 =
  16 16 16 16 16 16 16 16 16 16 16 16 16 16 16 16
  a6 a6 a6 a6 a6 a6 a6 a6 a6 a6 a6 a6 a6 a6 a6 a6
0x100000e0 =
  17 17 17 17 17 17 17 17 17 17 17 17 17 17 17 17
  a7 a7 a7 a7 a7 a7 a7 a7 a7 a7 a7 a7 a7 a7 a7 a7
0x10000100 =
  18 18 18 18 18 18 18 18 18 18 18 18 18 18 18 18
  a8 a8 a8 a8 a8 a8 a8 a8 a8 a8 a8 a8 a8 a8 a8 a8
0x10000120 =
  19 19 19 19 19 19 19 19 19 19 19 19 19 19 19 19
  a9 a9 a9 a9 a9 a9 a9 a9 a9 a9 a9 a9 a9 a9 a9 a9
0x10000140 =
  1a 1a 1a 1a 1a 1a 1a 1a 1a 1a 1a 1a 1a 1a 1a 1a
  aa aa aa aa aa aa aa aa aa aa aa aa aa aa aa aa
0x10000160 =
  1b 1b 1b 1b 1b 1b 1b 1b 1b 1b 1b 1b 1b 1b 1b 1b
  ab ab ab ab ab ab ab ab ab ab ab ab ab ab ab ab

[expect.mem]
0x10000200 =
  10 10 10 10 10 10 10 10 10 10 10 10 10 10 10 10
  a0 a0 a0 a0 a0 a0 a0 a0 a0 a0 a0 a0 a0 a0 a0 a0
0x10000220 =
  11 11 11 11 11 11 11 11 11 11 11 11 11 11 11 11
  a1 a1 a1 a1 a1 a1 a1 a1 a1 a1 a1 a1 a1 a1 a1 a1
0x10000240 =
  12 12 12 12 12 12 12 12 12 12 12 12 12 12 12 12
  a2 a2 a2 a2 a2 a2 a2 a2 a2 a2 a2 a2 a2 a2 a2 a2
0x10000260 =
  13 13 13 13 13 13 13 13 13 13 13 13 13 13 13 13
  a3 a3 a3 a3 a3 a3 a3 a3 a3 a3 a3 a3 a3 a3 a3 a3
0x10000280 =
  14 14 14 14 14 14 14 14 14 14 14 14 14 14 14 14
  a4 a4 a4 a4 a4 a4 a4 a4 a4 a4 a4 a4 a4 a4 a4 a4
0x100002a0 =
  15 15 15 15 15 15 15 15 15 15 15 15 15 15 15 15
  a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5 a5
0x100002c0 =
  16 16 16 16 16 16 16 16 16 16 16 16 16 16 16 16
  a6 a6 a6 a6 a6 a6 a6 a6 a6 a6 a6 a6 a6 a6 a6 a6
0x100002e0 =
  17 17 17 17 17 17 17 17 17 17 17 17 17 17 17 17
  a7 a7 a7 a7 a7 a7 a7 a7 a7 a7 a7 a7 a7 a7 a7 a7
0x10000300 =
  18 18 18 18 18 18 18 18 18 18 18 18 18 18 18 18
  a8 a8 a8 a8 a8 a8 a8 a8 a8 a8 a8 a8 a8 a8 a8 a8
0x10000320 =
  19 19 19 19 19 19 19 19 19 19 19 19 19 19 19 19
  a9 a9 a9 a9 a9 a9 a9 a9 a9 a9 a9 a9 a9 a9 a9 a9
0x10000340 =
  1a 1a 1a 1a 1a 1a 1a 1a 1a 1a 1a 1a 1a 1a 1a 1a
  aa aa aa aa aa aa aa aa aa aa aa aa aa aa aa aa
0x10000360 =
  1b 1b 1b 1b 1b 1b 1b 1b 1b 1b 1b 1b 1b 1b 1b 1b
  ab ab ab ab ab ab ab ab ab ab ab ab ab ab ab ab

--------
vmovdqu ymm0, [rdi]
vmovdqu ymm1, [rdi + 0x20]
vmovdqu ymm2, [rdi + 0x40]
vmovdqu ymm3, [rdi + 0x60]
vmovdqu ymm4, [rdi + 0x80]
vmovdqu ymm5, [rdi + 0xa0]
vmovdqu ymm6, [rdi + 0xc0]
vmovdqu ymm7, [rdi + 0xe0]
vmovdqu ymm8, [rdi + 0x100]
vmovdqu ymm9, [rdi + 0x120]
vmovdqu ymm10, [rdi + 0x140]
vmovdqu ymm11, [rdi + 0x160]
dec ecx
jz store
hlt

store:
vmovdqu [rdi + 0x200], ymm0
vmovdqu [rdi + 0x220], ymm1
vmovdqu [rdi + 0x240], ymm2
vmovdqu [rdi + 0x260], ymm3
vmovdqu [rdi + 0x280], ymm4
vmovdqu [rdi + 0x2a0], ymm5
vmovdqu [rdi + 0x2c0], ymm6
vmovdqu [rdi + 0x2e0], ymm7
vmovdqu [rdi + 0x300], ymm8
vmovdqu [rdi + 0x320], ymm9
vmovdqu [rdi + 0x340], ymm10
vmovdqu [rdi + 0x360], ymm11
hlt
