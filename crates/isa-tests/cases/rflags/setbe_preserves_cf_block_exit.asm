; SETBE temporarily inverts NZCV so ARM LS matches x86 CF||ZF.
; That invert must not leak into the published flags of a compiled unit;
; the next unit's SETC reads CF from context.
;
; Covers: stc, adc_rm64_imm32, setbe_rm8, setc_rm8
;
; block_budget 3,1 splits after SETBE.

@block_budget 3,1

[init.reg]
rax = 0
rcx = 0
rdx = 0

[expect.reg]
rax = 1
rcx = 0
rdx = 0

--------
stc
adc rax, 0
setbe cl
setc dl
hlt
