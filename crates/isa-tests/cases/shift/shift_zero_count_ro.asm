; Zero-count shifts/double-shifts with memory operands still perform the
; architectural no-op access sequence on writable memory. They must leave the
; value and flags unchanged, but they must not skip the memory operand.

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = u64:0x1122334455667788
0x10000008 = u64:0x8877665544332211
0x10000010 = u64:0x7fffffffffffffff
0x10000018 = u64:0x0123456789abcdef
0x10000020 = u64:0xfedcba9876543210
0x10000028 = u64:0x0102030405060708
0x10000030 = u64:0x1111111111111111
0x10000038 = u64:0x2222222222222222
0x10000040 = u64:0x3333333333333333
0x10000048 = u64:0x4444444444444444

[init.reg]
rdi = 0x10000000
rbx = 0x0f1e2d3c4b5a6978
rcx = 0
rflags = 0x8d7

[expect.reg]
rdi = 0x10000000
rbx = 0x0f1e2d3c4b5a6978
rcx = 0
rflags = 0x8d7

[expect.mem]
0x10000000 = u64:0x1122334455667788
0x10000008 = u64:0x8877665544332211
0x10000010 = u64:0x7fffffffffffffff
0x10000018 = u64:0x0123456789abcdef
0x10000020 = u64:0xfedcba9876543210
0x10000028 = u64:0x0102030405060708
0x10000030 = u64:0x1111111111111111
0x10000038 = u64:0x2222222222222222
0x10000040 = u64:0x3333333333333333
0x10000048 = u64:0x4444444444444444
--------
shl qword [rdi + 0x00], cl
shr qword [rdi + 0x08], cl
sar qword [rdi + 0x10], cl
shld qword [rdi + 0x18], rbx, cl
shrd qword [rdi + 0x20], rbx, cl
shl qword [rdi + 0x28], 0
shr qword [rdi + 0x30], 0
sar qword [rdi + 0x38], 0
shld qword [rdi + 0x40], rbx, 0
shrd qword [rdi + 0x48], rbx, 0
hlt
