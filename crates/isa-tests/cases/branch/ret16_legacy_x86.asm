; Test RETN imm16 with 16-bit operand size in 32-bit guest mode.
; Covers: retnw, retnw_imm16
;
; Both return targets are real executable addresses pushed at runtime so the
; ret transfers land on instructions instead of unmapped memory: a popped
; target that cannot be fetched is delivered as a fault at the RET boundary
; and restores RSP, which would hide the stack adjustment under test.

@guest_mode x86
@stack

[init.reg]
rip = 0x4000
rsp = 0x10001000

[expect.reg]
; push bx (-2), push cx (-2), o16 ret (+2), o16 ret 4 (+2 +4): RSP += 4
rsp = 0x10001004

--------
    call .gp
.gp:
    pop eax
    lea ebx, [eax + .second - .gp]
    lea ecx, [eax + .first - .gp]
    push bx
    push cx
    o16 ret
.first:
    o16 ret 4
.second:
    hlt
