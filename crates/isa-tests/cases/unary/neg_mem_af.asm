; Verify memory NEG publishes AF for dword/qword operands.

[init.map]
0x10000000 = rw, 4096

[init.reg]
rdi = 0x10000000
rsi = 0x10000020

[init.mem]
0x10000000 =
  01 00 00 00 00 00 00 00
  01 00 00 00 00 00 00 00

[expect.mem]
0x10000000 =
  FF FF FF FF 00 00 00 00
  FF FF FF FF FF FF FF FF
0x10000020 = 97 97

--------
sub eax, eax
neg dword [rdi]
lahf
mov [rsi + 0], ah

sub eax, eax
neg qword [rdi + 8]
lahf
mov [rsi + 1], ah

hlt
