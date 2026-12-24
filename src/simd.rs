//! Runtime dispatch of numeric loops to newer x86-64 instructions.
//!
//! This is the crate's only `unsafe` code. Portable x86-64 builds may only
//! assume SSE2; a [`Kernel`] run through [`run`] is compiled a second time
//! with newer instructions enabled and that copy is used when the CPU has
//! them. Kernels are ordinary safe Rust and do exact integer arithmetic or
//! the same IEEE operations in the same order in every copy, so results
//! never depend on the CPU. Other targets (aarch64 always has NEON) run the
//! kernel directly.

/// A loop worth compiling for newer instructions. Implementations must mark
/// `run` (and what it calls) `#[inline(always)]`, so that the whole loop is
/// compiled inside the dispatching function.
pub trait Kernel {
    /// Result of the loop.
    type Out;
    /// Execute the loop.
    fn run(self) -> Self::Out;
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod hw {
    use super::Kernel;

    // SAFETY: only called by `super::run` after `is_x86_feature_detected!`
    // confirmed the enabled feature on this CPU; the body is safe code.
    #[target_feature(enable = "popcnt")]
    pub unsafe fn popcnt<K: Kernel>(k: K) -> K::Out {
        k.run()
    }
}

/// Run `k` with the best instructions available.
#[inline]
pub fn run<K: Kernel>(k: K) -> K::Out {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("popcnt") {
            // SAFETY: the feature was detected just above.
            #[allow(unsafe_code)]
            return unsafe { hw::popcnt(k) };
        }
    }
    k.run()
}
