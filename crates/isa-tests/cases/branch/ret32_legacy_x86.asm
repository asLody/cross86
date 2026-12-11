; Test RETN imm16 with 32-bit operand size in 32-bit guest mode.
; Covers: retnd, retnd_imm16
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
; push ebx (-4), push ecx (-4), ret (+4), ret 8 (+4 +8): RSP += 8
rsp = 0x10001008

--------
    call .gp
.gp:
    pop eax
    lea ebx, [eax + .second - .gp]
    lea ecx, [eax + .first - .gp]
    push ebx
    push ecx
    ret
.first:
    ret 8
.second:
    hlt
