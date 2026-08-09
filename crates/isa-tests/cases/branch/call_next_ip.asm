; CALL rel32 to the next instruction should act like a push and continue.
; Covers: call_rel32_64 next-IP special-case

[init.reg]
rsp = 0x10001000

[init.map]
0x10000000 = rw, 8192

[expect.reg]
rsp = 0x10001000
rbx = 0x1

--------
call .next
.next:
pop rax
mov rbx, 1
hlt
