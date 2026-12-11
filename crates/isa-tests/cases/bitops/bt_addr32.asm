[init.reg]
rdi = 0x123410000008

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = u64:0x8000000000000000
0x10000008 = u64:0

[expect.mem]
0x10000000 = u64:0
0x10000008 = u64:0x0000000200000000
0x10000010 = 01 01 00 01

--------
mov ecx, -1
bt dword [edi], ecx
setc [edi+8]
lock btr word [edi], cx
setc [edi+9]
mov ecx, 33
bts dword [edi], ecx
setc [edi+10]
btc qword [edi], rcx
setc [edi+11]
lock btc qword [edi], rcx
hlt
