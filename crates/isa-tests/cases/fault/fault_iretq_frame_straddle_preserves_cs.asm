; Fault-precision for IRETQ: the 64-bit IRET frame is { RIP, CS, RFLAGS, RSP, SS }.
; x86 retires NOTHING if any frame load faults. Here the RIP/CS/RFLAGS slots are
; readable but the trailing RSP/SS pair sits on the next (unmapped guard) page, so
; the final load faults. CS must still hold the pre-IRET selector (0x33), not the
; frame's selector (0x99), and RIP/RSP must be precise so the fault restarts IRET.
;
; Frame layout (RSP = 0x200000fe8, one 4K mapping at 0x200000000 with guard above):
;   [RSP+0]  RIP    = 0x400123     readable
;   [RSP+8]  CS     = 0x99         readable (frame selector, must NOT retire)
;   [RSP+16] RFLAGS = 0x202        readable (last qword of the page)
;   [RSP+24] RSP                  unmapped guard page  <-- faults here
;   [RSP+32] SS                   unmapped guard page

[init.reg]
rsp = 0x200000fe8
cs = 0x33
ss = 0x2b

[init.map]
0x200000000 = rw, 4096

[init.mem]
0x200000fe8 = 23 01 40 00 00 00 00 00 99 00 00 00 00 00 00 00 02 02 00 00 00 00 00 00

[expect.fault]
signal = sigsegv
rip = 0

[expect.reg]
rsp = 0x200000fe8
cs = 0x33
ss = 0x2b

--------
iretq
