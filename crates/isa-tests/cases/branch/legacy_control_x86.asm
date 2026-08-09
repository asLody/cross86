; Test legacy near call/jmp coverage in 32-bit guest mode.
; Executes CALL rel16 to validate 16-bit return-address push width. The rest of
; the new legacy branch opcodes remain in dead code for decode coverage.
;
; Covers: call_rel16, call_rel32_32, call_rm16, call_rm32,
;         jmp_rel16, jmp_rel32_32, jmp_rm16, jmp_rm32,
;         jmp_ptr1616, jmp_ptr1632, call_ptr1616, call_ptr1632,
;         retfw, retfd, retfw_imm16, retfd_imm16

@guest_mode x86
@stack

[init.reg]
rip = 0x4000
rsp = 0x10001000

[expect.reg]
rip = 0x4007
rsp = 0x10000FFE

[expect.mem]
0x10000FFE = 04 40

--------
o16 call .target16
hlt

.target16:
hlt

; Dead code coverage for the rest of the legacy branch family.
call .target32
mov eax, .target_rm32
call eax
mov ax, .target_rm16
o16 call ax
jmp .target32
o16 jmp .target16
mov eax, .target_rm32
jmp eax
mov ax, .target_rm16
o16 jmp ax
db 0xEA, 0x78, 0x56, 0x00, 0x00, 0x34, 0x12        ; jmp far 0x1234:0x5678
db 0x66, 0xEA, 0x78, 0x56, 0x34, 0x12              ; o16 jmp far 0x1234:0x5678
db 0x9A, 0x78, 0x56, 0x00, 0x00, 0x34, 0x12        ; call far 0x1234:0x5678
db 0x66, 0x9A, 0x78, 0x56, 0x34, 0x12              ; o16 call far 0x1234:0x5678
retf
retf 4
o16 retf
o16 retf 4

.target32:
hlt
.target_rm32:
hlt
.target_rm16:
hlt
