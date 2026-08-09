[init.reg]
rbx = 0x10000000
fp_control = 0x037f

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = 7f 12 ff ff ff ff

[expect.reg]
rbx = 0x10000000
fp_control = 0x127f

[expect.mem]
0x10000000 = 7f 12 7f 12 7f 12
--------
fldcw [rbx]
fnstcw [rbx + 2]
fstcw [rbx + 4]
hlt
