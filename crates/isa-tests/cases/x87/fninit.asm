[init.reg]
fp_control = 0x127f
fp_status = 0xffff

[expect.reg]
fp_control = 0x037f
fp_status = 0x0000
--------
fninit
hlt
