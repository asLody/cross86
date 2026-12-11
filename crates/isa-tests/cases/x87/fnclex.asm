[init.reg]
fp_status = 0xffff

[expect.reg]
fp_status = 0x7f00
--------
fnclex
hlt
