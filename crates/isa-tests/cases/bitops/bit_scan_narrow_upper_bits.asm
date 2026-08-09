; Narrow bit scans must ignore the source register's upper bits.
; Covers: bsf_r16_rm16, bsr_r16_rm16, lzcnt_r16_rm16

[init.reg]
rax = 0x1122334455667788
rbx = 0x2233445566778899
rcx = 0x33445566778899AA
rsi = 0xFFFF000100000005

[expect.reg]
rax = 0x1122334455660000
rbx = 0x2233445566770002
rcx = 0x334455667788000D
rsi = 0xFFFF000100000005

--------
bsf ax, si
bsr bx, si
lzcnt cx, si
hlt
