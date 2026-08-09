; Preserve both 128-bit halves of a YMM value across compiled-unit transfers.
; A lost high half produces the same 16-byte-on/16-byte-off pattern seen in
; packed pixel buffers.

@stack

[init.reg]
rdi = 0x10010000

[init.map]
0x10010000 = rw, 4096

[init.mem]
0x10010000 =
  00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f
  10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f
0x10010020 =
  80 80 80 80 80 80 80 80 80 80 80 80 80 80 80 80
  80 80 80 80 80 80 80 80 80 80 80 80 80 80 80 80

[expect.mem]
0x10010040 =
  80 81 82 83 84 85 86 87 88 89 8a 8b 8c 8d 8e 8f
  90 91 92 93 94 95 96 97 98 99 9a 9b 9c 9d 9e 9f

--------
vmovdqu ymm0, [rdi]
vpxor ymm0, ymm0, [rdi + 0x20]
jmp run_transfer

store_result:
vmovdqu [rdi + 0x40], ymm0
ret

run_transfer:
call store_result
hlt
