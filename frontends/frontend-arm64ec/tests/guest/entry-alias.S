.text
.globl "#call_dispatch"
"#call_dispatch":
  stp x29, x30, [sp, #-16]!
  mov x29, sp
  mov x16, x0
  mov x9, x1
  blr x16
  ldp x29, x30, [sp], #16
  ret
