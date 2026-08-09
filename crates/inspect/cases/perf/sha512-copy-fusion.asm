; Scalar SHA-512 round copy chains from OpenSSL libcrypto.
; AArch64 three-address lowering should consume the original MOV sources:
;   mov r13,r8 ... ror r13,23  -> ror r13_host,r8_host,#23
;   mov r14,rax ... ror r14,5  -> ror r14_host,rax_host,#5
;   mov r15,r9  ... xor r15,r10 -> eor r15_host,r9_host,r10_host
; None of the three register MOVs should emit host code.
mov r13, r8
add r12, r15
mov r14, rax
ror r13, 23
mov r15, r9
xor r13, r8
ror r14, 5
xor r15, r10
xor r14, rax
and r15, r8
ret
