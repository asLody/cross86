; Representative legacy SSE aligned-memory fault.
; Covers:
;   pshufd xmm, xmmm128, imm8  (misaligned m128 must #GP)

@stack

[init.reg]
rbx = 0x10010000
rsp = 0x10001000

[init.map]
0x10010000 = rw, 4096

[init.mem]
0x10010000 =
  00 01 02 03 10 11 12 13 20 21 22 23 30 31 32 33
  40 41 42 43

[expect.fault]
signal = sigsegv
trap = gp
error_code = 0
rip = 0

--------
pshufd xmm0, [rbx + 1], 0x00
hlt
