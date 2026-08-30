; CALL rel32/rel16 to the next instruction should act like a push and continue.
; Covers: call_rel32_32, call_rel16

@guest_mode x86

[init.reg]
; Near rel16 targets truncate EIP to 16 bits.
rip = 0x4000
rsp = 0x10001000

[init.map]
0x10000000 = rw, 8192

[expect.reg]
rsp = 0x10001000
rcx = 0x1
rdx = 0x1

--------
call .next32
.next32:
pop eax
mov ecx, 1

; o16 call $+4 — rel16 target equals next IP, followed by o16 pop bx
; Encode directly so the test exercises the exact rel16 form we optimize.
db 0x66, 0xE8, 0x00, 0x00
db 0x66, 0x5B

mov edx, 1
hlt
