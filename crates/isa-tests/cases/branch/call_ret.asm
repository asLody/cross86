; Test CALL rel32 instruction.
; CALL pushes return address to stack and terminates block.
; Covers: call_rel32_64
;
; We verify RSP was decremented by 8 (return address pushed).

[init.reg]
rsp = 0x10001000
rax = 0x42

[init.map]
0x10000000 = rw, 8192

[expect.exit]
tag = call

[expect.reg]
; CALL decrements RSP by 8
rsp = 0x10000FF8
; rax unchanged
rax = 0x42

--------
mov rax, 0x42
call .target

; Dead code after call — never reached but decoded for coverage
; Include JMP rel8, JMP rel32, CALL rm64, JMP rm64 for coverage
db 0xEB, 0x00         ; jmp rel8 (+0)
db 0xE9               ; jmp rel32
dd 0x00000000
db 0xFF, 0xD0         ; call rax (call_rm64)
db 0xFF, 0xE0         ; jmp rax (jmp_rm64)
db 0xC3               ; ret (retnq)
db 0xC2, 0x08, 0x00   ; ret 8 (retnq_imm16)

.target:
