.text

.macro vdso_thunk id
  .byte 0x0f, 0x3f, \id
  ret
.endm

.p2align 4
.globl __vdso_time
.type __vdso_time, @function
__vdso_time:
  vdso_thunk 1
.size __vdso_time, .-__vdso_time
.globl time
.set time, __vdso_time

.p2align 4
.globl __vdso_gettimeofday
.type __vdso_gettimeofday, @function
__vdso_gettimeofday:
  vdso_thunk 2
.size __vdso_gettimeofday, .-__vdso_gettimeofday
.globl gettimeofday
.set gettimeofday, __vdso_gettimeofday

.p2align 4
.globl __vdso_clock_gettime
.type __vdso_clock_gettime, @function
__vdso_clock_gettime:
  vdso_thunk 3
.size __vdso_clock_gettime, .-__vdso_clock_gettime
.globl clock_gettime
.set clock_gettime, __vdso_clock_gettime

.p2align 4
.globl __vdso_clock_getres
.type __vdso_clock_getres, @function
__vdso_clock_getres:
  vdso_thunk 4
.size __vdso_clock_getres, .-__vdso_clock_getres
.globl clock_getres
.set clock_getres, __vdso_clock_getres

.p2align 4
.globl __vdso_getcpu
.type __vdso_getcpu, @function
__vdso_getcpu:
  vdso_thunk 5
.size __vdso_getcpu, .-__vdso_getcpu
.globl getcpu
.set getcpu, __vdso_getcpu

.p2align 4
.globl __vdso_getrandom
.type __vdso_getrandom, @function
__vdso_getrandom:
  vdso_thunk 6
.size __vdso_getrandom, .-__vdso_getrandom
.globl getrandom
.set getrandom, __vdso_getrandom
