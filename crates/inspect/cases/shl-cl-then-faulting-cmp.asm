; Hot loop30m pattern (CPython eval loop): a variable shift whose flags are
; dead on the normal path because the next instruction is a faultable read-only
; memory compare that overwrites all flags. cross86 still emits the
; shift's CF/OF/PF because the faultable cmp keeps fault_read = ARITH_FLAGS
; (precise-exception requirement). xtajit emits the shift as a single `lsl`
; and defers flags via a recipe descriptor. See
; doc/current-performance-and-xtajit-notes.md.
shl rdx, cl
cmp byte [rsi+0xa], 0
je .skip
nop
.skip:
hlt
