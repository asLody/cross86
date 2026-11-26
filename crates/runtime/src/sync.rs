use core::cell::UnsafeCell;
use core::hint::spin_loop;
use core::marker::PhantomData;
use core::ops::{Deref, DerefMut};
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

const PARKING_UNLOCKED: u32 = 0;
const PARKING_LOCKED: u32 = 1;
const PARKING_CONTENDED: u32 = 2;
const PARKING_SPIN_LIMIT: u32 = 40;
const RW_WRITER_LOCKED: u32 = 1 << 31;
const RW_WRITER_WAITERS_STEP: u32 = 1 << 16;
const RW_WRITER_WAITERS_MASK: u32 = 0x7fff << 16;
const RW_READER_MASK: u32 = 0xffff;
const RW_READER_MAX: u32 = 0xfffe;

#[derive(Debug)]
pub struct SpinMutex<T> {
    locked: AtomicBool,
    value: UnsafeCell<T>,
}

impl<T> SpinMutex<T> {
    #[must_use]
    #[inline]
    pub const fn new(value: T) -> Self {
        Self {
            locked: AtomicBool::new(false),
            value: UnsafeCell::new(value),
        }
    }

    #[must_use]
    #[inline]
    pub fn into_inner(self) -> T {
        self.value.into_inner()
    }

    #[must_use]
    #[inline]
    pub fn try_lock(&self) -> Option<SpinMutexGuard<'_, T>> {
        if self
            .locked
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            Some(SpinMutexGuard { mutex: self })
        } else {
            None
        }
    }

    #[must_use]
    #[inline]
    pub fn lock(&self) -> SpinMutexGuard<'_, T> {
        while self
            .locked
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            while self.locked.load(Ordering::Relaxed) {
                spin_loop();
            }
        }
        SpinMutexGuard { mutex: self }
    }

    /// # Safety
    ///
    /// Only sound in a freshly forked child before any other thread of the
    /// child exists: it clears the lock word without owning the lock, which
    /// would hand two threads the same critical section anywhere else.
    #[inline]
    pub unsafe fn force_unlock_after_fork(&self) {
        self.locked.store(false, Ordering::Relaxed);
    }
}

#[derive(Debug)]
pub struct SpinMutexGuard<'a, T> {
    mutex: &'a SpinMutex<T>,
}

impl<T> Deref for SpinMutexGuard<'_, T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        unsafe { &*self.mutex.value.get() }
    }
}

impl<T> DerefMut for SpinMutexGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        unsafe { &mut *self.mutex.value.get() }
    }
}

impl<T> Drop for SpinMutexGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        self.mutex.locked.store(false, Ordering::Release);
    }
}

unsafe impl<T: Send> Send for SpinMutex<T> {}
unsafe impl<T: Send> Sync for SpinMutex<T> {}

#[derive(Debug)]
pub struct SpinRwLock<T> {
    state: AtomicU32,
    value: UnsafeCell<T>,
}

impl<T> SpinRwLock<T> {
    #[must_use]
    #[inline]
    pub const fn new(value: T) -> Self {
        Self {
            state: AtomicU32::new(0),
            value: UnsafeCell::new(value),
        }
    }

    #[must_use]
    #[inline]
    pub fn read(&self) -> SpinRwLockReadGuard<'_, T> {
        loop {
            let state = self.state.load(Ordering::Relaxed);
            if state & (RW_WRITER_LOCKED | RW_WRITER_WAITERS_MASK) == 0
                && (state & RW_READER_MASK) < RW_READER_MAX
            {
                if self
                    .state
                    .compare_exchange_weak(state, state + 1, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
                {
                    return SpinRwLockReadGuard {
                        lock: self,
                        _not_send: PhantomData,
                    };
                }
            } else {
                spin_loop();
            }
        }
    }

    #[must_use]
    #[inline]
    pub fn write(&self) -> SpinRwLockWriteGuard<'_, T> {
        if self
            .state
            .compare_exchange(0, RW_WRITER_LOCKED, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            return SpinRwLockWriteGuard {
                lock: self,
                _not_send: PhantomData,
            };
        }
        self.write_contended()
    }

    #[cold]
    #[inline(never)]
    fn write_contended(&self) -> SpinRwLockWriteGuard<'_, T> {
        loop {
            let state = self.state.load(Ordering::Relaxed);
            if state & RW_WRITER_WAITERS_MASK != RW_WRITER_WAITERS_MASK {
                if self
                    .state
                    .compare_exchange_weak(
                        state,
                        state + RW_WRITER_WAITERS_STEP,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    )
                    .is_ok()
                {
                    break;
                }
            } else {
                spin_loop();
            }
        }
        loop {
            let state = self.state.load(Ordering::Relaxed);
            if state & (RW_WRITER_LOCKED | RW_READER_MASK) == 0 {
                if self
                    .state
                    .compare_exchange_weak(
                        state,
                        (state - RW_WRITER_WAITERS_STEP) | RW_WRITER_LOCKED,
                        Ordering::Acquire,
                        Ordering::Relaxed,
                    )
                    .is_ok()
                {
                    return SpinRwLockWriteGuard {
                        lock: self,
                        _not_send: PhantomData,
                    };
                }
            } else {
                spin_loop();
            }
        }
    }
}

#[derive(Debug)]
pub struct SpinRwLockReadGuard<'a, T> {
    lock: &'a SpinRwLock<T>,
    _not_send: PhantomData<*const ()>,
}

unsafe impl<T: Sync> Sync for SpinRwLockReadGuard<'_, T> {}

impl<T> Deref for SpinRwLockReadGuard<'_, T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        unsafe { &*self.lock.value.get() }
    }
}

impl<T> Drop for SpinRwLockReadGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        self.lock.state.fetch_sub(1, Ordering::Release);
    }
}

#[derive(Debug)]
pub struct SpinRwLockWriteGuard<'a, T> {
    lock: &'a SpinRwLock<T>,
    _not_send: PhantomData<*const ()>,
}

unsafe impl<T: Sync> Sync for SpinRwLockWriteGuard<'_, T> {}

impl<T> SpinRwLockWriteGuard<'_, T> {
    #[inline]
    pub unsafe fn unlock_after_fork_child(self) {
        self.lock.state.store(0, Ordering::Release);
        core::mem::forget(self);
    }
}

impl<T> Deref for SpinRwLockWriteGuard<'_, T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        unsafe { &*self.lock.value.get() }
    }
}

impl<T> DerefMut for SpinRwLockWriteGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        unsafe { &mut *self.lock.value.get() }
    }
}

impl<T> Drop for SpinRwLockWriteGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        self.lock
            .state
            .fetch_and(!RW_WRITER_LOCKED, Ordering::Release);
    }
}

unsafe impl<T: Send> Send for SpinRwLock<T> {}
unsafe impl<T: Send + Sync> Sync for SpinRwLock<T> {}

#[derive(Debug)]
pub struct ParkingMutex<T> {
    state: AtomicU32,
    value: UnsafeCell<T>,
}

impl<T> ParkingMutex<T> {
    #[must_use]
    #[inline]
    pub const fn new(value: T) -> Self {
        Self {
            state: AtomicU32::new(PARKING_UNLOCKED),
            value: UnsafeCell::new(value),
        }
    }

    #[must_use]
    #[inline]
    pub fn lock(&self) -> ParkingMutexGuard<'_, T> {
        if self
            .state
            .compare_exchange(
                PARKING_UNLOCKED,
                PARKING_LOCKED,
                Ordering::Acquire,
                Ordering::Relaxed,
            )
            .is_err()
        {
            self.lock_contended();
        }
        ParkingMutexGuard {
            mutex: self,
            _not_send: PhantomData,
        }
    }

    #[cold]
    #[inline(never)]
    fn lock_contended(&self) {
        let mut state = self.spin();
        if state == PARKING_UNLOCKED {
            match self.state.compare_exchange(
                PARKING_UNLOCKED,
                PARKING_LOCKED,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(current) => state = current,
            }
        }
        loop {
            if state != PARKING_CONTENDED
                && self.state.swap(PARKING_CONTENDED, Ordering::Acquire) == PARKING_UNLOCKED
            {
                return;
            }
            futex_wait(&self.state, PARKING_CONTENDED);
            state = self.spin();
        }
    }

    #[inline]
    fn spin(&self) -> u32 {
        let mut spins = PARKING_SPIN_LIMIT;
        loop {
            let state = self.state.load(Ordering::Relaxed);
            if state != PARKING_LOCKED || spins == 0 {
                return state;
            }
            spin_loop();
            spins -= 1;
        }
    }

    #[inline]
    pub unsafe fn force_unlock_after_fork(&self) {
        self.state.store(PARKING_UNLOCKED, Ordering::Relaxed);
    }
}

#[derive(Debug)]
pub struct ParkingMutexGuard<'a, T> {
    mutex: &'a ParkingMutex<T>,
    _not_send: PhantomData<*const ()>,
}

unsafe impl<T: Sync> Sync for ParkingMutexGuard<'_, T> {}

impl<T> Deref for ParkingMutexGuard<'_, T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        unsafe { &*self.mutex.value.get() }
    }
}

impl<T> DerefMut for ParkingMutexGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        unsafe { &mut *self.mutex.value.get() }
    }
}

impl<T> Drop for ParkingMutexGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        if self.mutex.state.swap(PARKING_UNLOCKED, Ordering::Release) == PARKING_CONTENDED {
            wake_one(&self.mutex.state);
        }
    }
}

unsafe impl<T: Send> Send for ParkingMutex<T> {}
unsafe impl<T: Send> Sync for ParkingMutex<T> {}

#[cold]
#[inline(never)]
fn wake_one(state: &AtomicU32) {
    futex_wake(state, 1);
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn futex_wait(state: &AtomicU32, expected: u32) {
    unsafe {
        core::arch::asm!(
            "svc #0",
            in("x8") 98_usize,
            inout("x0") core::ptr::from_ref(state) as usize => _,
            in("x1") 128_usize,
            in("x2") expected as usize,
            in("x3") 0_usize,
            in("x4") 0_usize,
            in("x5") 0_usize,
            options(nostack),
        );
    }
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn futex_wake(state: &AtomicU32, count: u32) {
    unsafe {
        core::arch::asm!(
            "svc #0",
            in("x8") 98_usize,
            inout("x0") core::ptr::from_ref(state) as usize => _,
            in("x1") 129_usize,
            in("x2") count as usize,
            options(nostack),
        );
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn futex_wait(state: &AtomicU32, expected: u32) {
    unsafe {
        core::arch::asm!(
            "syscall",
            inout("rax") 202_usize => _,
            in("rdi") core::ptr::from_ref(state) as usize,
            in("rsi") 128_usize,
            in("rdx") expected as usize,
            in("r10") 0_usize,
            in("r8") 0_usize,
            in("r9") 0_usize,
            out("rcx") _,
            out("r11") _,
            options(nostack),
        );
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn futex_wake(state: &AtomicU32, count: u32) {
    unsafe {
        core::arch::asm!(
            "syscall",
            inout("rax") 202_usize => _,
            in("rdi") core::ptr::from_ref(state) as usize,
            in("rsi") 129_usize,
            in("rdx") count as usize,
            out("rcx") _,
            out("r11") _,
            options(nostack),
        );
    }
}

#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
)))]
fn futex_wait(_state: &AtomicU32, _expected: u32) {
    spin_loop();
}

#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
)))]
fn futex_wake(_state: &AtomicU32, _count: u32) {}

#[cfg(test)]
mod tests {
    extern crate std;

    use alloc::sync::Arc;
    use alloc::vec::Vec;
    use std::thread;

    use super::{ParkingMutex, SpinRwLock};

    #[test]
    fn parking_mutex_serializes_concurrent_increments() {
        let shared = Arc::new(ParkingMutex::new(0_usize));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let shared = Arc::clone(&shared);
            handles.push(thread::spawn(move || {
                for _ in 0..2000 {
                    *shared.lock() += 1;
                }
            }));
        }
        for handle in handles {
            assert!(handle.join().is_ok());
        }
        assert_eq!(*shared.lock(), 16_000);
    }

    #[test]
    fn spin_rwlock_serializes_writers_and_allows_readers() {
        let shared = Arc::new(SpinRwLock::new(0_usize));
        let mut handles = Vec::new();
        for tid in 0..8 {
            let shared = Arc::clone(&shared);
            handles.push(thread::spawn(move || {
                for step in 0..1000 {
                    if (tid + step) % 4 == 0 {
                        *shared.write() += 1;
                    } else {
                        let _ = *shared.read();
                    }
                }
            }));
        }
        for handle in handles {
            assert!(handle.join().is_ok());
        }
        assert_eq!(*shared.read(), 2_000);
    }
}
