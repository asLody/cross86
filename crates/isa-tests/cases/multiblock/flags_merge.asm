; Test multiblock CF correctness at merge point.
; Two paths (CMP taken vs ADD fallthrough) set different flags,
; then converge at .merge where ADC checks CF is correct.
;
; rax=5 → JE taken → SUB rbx,0 (CF=0) → merge → ADC rdx,0 → rdx=10
;
; Coverage: je_rel8_64, jmp_rel8_64, adc_rm64_imm8

[init.reg]
rax = 5
rbx = 0
rdx = 10

[expect.reg]
rax = 5
rbx = 0
rdx = 10

--------
cmp rax, 5
je .taken
add rbx, 1
jmp .merge
.taken:
sub rbx, 0
.merge:
adc rdx, 0
hlt
