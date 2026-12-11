; Publishing SUB flags through one-instruction units must preserve AF for a
; successor atomic RMW that faults before completing its flag update.

@block_budget 1,1

[init.reg]
rbx = 0x10
r14 = 1
rsi = 0x10000000
rflags = 0x202

[init.map]
0x10000000 = r, 4096

[init.mem]
0x10000000 = u64:0x1122334455667788

[expect.fault]
signal = sigsegv
address = 0x10000000
rip = 7

[expect.reg]
rbx = 0xf
r14 = 1
rsi = 0x10000000
rflags = 0x216

[expect.mem]
0x10000000 = u64:0x1122334455667788

--------
sub rbx, r14
movzx rbx, bl
lock dec qword [rsi]
