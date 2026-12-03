/*
 * Copyright (c) 2023.
 *
 * This software is free software;
 *
 * You can redistribute it or modify it under terms of the MIT, Apache License or Zlib license
 */

#![cfg(target_arch = "aarch64")]
//! AVX optimised IDCT.
//!
//! Okay not thaat optimised.
//!
//!
//! # The implementation
//! The implementation is neatly broken down into two operations.
//!
//! 1. Test for zeroes
//! > There is a shortcut method for idct  where when all AC values are zero, we can get the answer really quickly.
//!  by scaling the 1/8th of the DCT coefficient of the block to the whole block and level shifting.
//!
//! 2. If above fails, we proceed to carry out IDCT as a two pass one dimensional algorithm.
//! IT does two whole scans where it carries out IDCT on all items
//! After each successive scan, data is transposed in register(thank you x86 SIMD powers). and the second
//! pass is carried out.
//!
//! The code is not super optimized, it produces bit identical results with scalar code hence it's
//! `mm256_add_epi16`
//! and it also has the advantage of making this implementation easy to maintain.

#![cfg(feature = "neon")]

use core::arch::aarch64::*;

use crate::unsafe_utils::{transpose, YmmRegister};

const SCALE_BITS: i32 = 512 + 65536 + (128 << 17);


#[inline]
#[target_feature(enable = "neon")]
unsafe fn pack_16(a: int32x4x2_t) -> int16x8_t {
    vcombine_s16(vqmovn_s32(a.0), vqmovn_s32(a.1))
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn condense_bottom_16(a: int32x4x2_t, b: int32x4x2_t) -> int16x8x2_t {
    int16x8x2_t(pack_16(a), pack_16(b))
}

#[target_feature(enable = "neon")]
#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::similar_names,
    clippy::op_ref,
    unused_assignments,
    clippy::zero_prefixed_literal
)]
pub unsafe fn idct_neon(
    in_vector: &mut [i32; 64], out_vector: &mut [i16], stride: usize
) {
    let mut pos = 0;

    // load into registers
    //
    // We sign extend i16's to i32's and calculate them with extended precision and
    // later reduce them to i16's when we are done carrying out IDCT

    let mut row0 = YmmRegister::load(in_vector[00..].as_ptr().cast());
    let mut row1 = YmmRegister::load(in_vector[08..].as_ptr().cast());
    let mut row2 = YmmRegister::load(in_vector[16..].as_ptr().cast());
    let mut row3 = YmmRegister::load(in_vector[24..].as_ptr().cast());
    let mut row4 = YmmRegister::load(in_vector[32..].as_ptr().cast());
    let mut row5 = YmmRegister::load(in_vector[40..].as_ptr().cast());
    let mut row6 = YmmRegister::load(in_vector[48..].as_ptr().cast());
    let mut row7 = YmmRegister::load(in_vector[56..].as_ptr().cast());

    // Forward DCT and quantization may cause all the AC terms to be zero, for such
    // cases we can try to accelerate it

    // Basically the poop is that whenever the array has 63 zeroes, its idct is
    // (arr[0]>>3)or (arr[0]/8) propagated to all the elements.
    // We first test to see if the array contains zero elements and if it does, we go the
    // short way.
    //
    // This reduces IDCT overhead from about 39% to 18 %, almost half

    // Do another load for the first row, we don't want to check DC value, because
    // we only care about AC terms
    // TODO this should be a shift/shuffle, not a likely unaligned load
    let row8 = YmmRegister::load(in_vector[1..].as_ptr().cast());

    let or_tree = (((row1 | row8) | (row2 | row3)) | ((row4 | row5) | (row6 | row7)));

    if or_tree.all_zero() {
        // AC terms all zero, idct of the block is ( coeff[0] * qt[0] )/8 + 128 (bias)
        // (and clamped to 255)
        // Round by adding 0.5 * (1 << 3) and offset by adding (128 << 3) before scaling
        let coeff = ((in_vector[0] + 4 + 1024) >> 3).clamp(0, 255) as i16;
        let idct_value = vdupq_n_s16(coeff);

        macro_rules! store {
            ($pos:tt,$value:tt) => {
                // store
                vst1q_s16(
                    out_vector
                        .get_mut($pos..$pos + 8)
                        .unwrap()
                        .as_mut_ptr()
                        .cast(),
                    $value
                );
                $pos += stride;
            };
        }
        store!(pos, idct_value);
        store!(pos, idct_value);
        store!(pos, idct_value);
        store!(pos, idct_value);

        store!(pos, idct_value);
        store!(pos, idct_value);
        store!(pos, idct_value);
        store!(pos, idct_value);

        return;
    }

    macro_rules! dct_pass {
        ($SCALE_BITS:tt,$scale:tt) => {
            // There are a lot of ways to do this
            // but to keep it simple(and beautiful), ill make a direct translation of the
            // scalar code to also make this code fully transparent(this version and the non
            // avx one should produce identical code.)

            // Compiler does a pretty good job of optimizing add + mul pairs
            // into multiply-acumulate pairs

            // even part
            let p1 = (row2 + row6) * 2217;

            let mut t2 = p1 + row6 * -7567;
            let mut t3 = p1 + row2 * 3135;

            let mut t0 = (row0 + row4).const_shl::<12>();
            let mut t1 = (row0 - row4).const_shl::<12>();

            let x0 = t0 + t3 + $SCALE_BITS;
            let x3 = t0 - t3 + $SCALE_BITS;
            let x1 = t1 + t2 + $SCALE_BITS;
            let x2 = t1 - t2 + $SCALE_BITS;

            let p3 = row7 + row3;
            let p4 = row5 + row1;
            let p1 = row7 + row1;
            let p2 = row5 + row3;
            let p5 = (p3 + p4) * 4816;

            t0 = row7 * 1223;
            t1 = row5 * 8410;
            t2 = row3 * 12586;
            t3 = row1 * 6149;

            let p1 = p5 + p1 * -3685;
            let p2 = p5 + (p2 * -10497);
            let p3 = p3 * -8034;
            let p4 = p4 * -1597;

            t3 += p1 + p4;
            t2 += p2 + p3;
            t1 += p2 + p4;
            t0 += p1 + p3;

            row0 = (x0 + t3).const_shra::<$scale>();
            row1 = (x1 + t2).const_shra::<$scale>();
            row2 = (x2 + t1).const_shra::<$scale>();
            row3 = (x3 + t0).const_shra::<$scale>();

            row4 = (x3 - t0).const_shra::<$scale>();
            row5 = (x2 - t1).const_shra::<$scale>();
            row6 = (x1 - t2).const_shra::<$scale>();
            row7 = (x0 - t3).const_shra::<$scale>();
        };
    }

    // Process rows
    dct_pass!(512, 10);
    transpose(
        &mut row0, &mut row1, &mut row2, &mut row3, &mut row4, &mut row5, &mut row6, &mut row7
    );

    // process columns
    dct_pass!(SCALE_BITS, 17);
    transpose(
        &mut row0, &mut row1, &mut row2, &mut row3, &mut row4, &mut row5, &mut row6, &mut row7
    );

    // Pack i32 to i16's,
    // clamp them to be between 0-255
    // Undo shuffling
    // Store back to array

    // This could potentially be reorganized to take advantage of the multi-register stores
    macro_rules! permute_store {
        ($x:tt,$y:tt,$index:tt,$out:tt) => {
            let a = condense_bottom_16($x, $y);

            // Clamp the values after packing, we can clamp more values at once
            let b = clamp256_neon(a);

            // store first vector
            vst1q_s16(
                ($out)
                    .get_mut($index..$index + 8)
                    .unwrap()
                    .as_mut_ptr()
                    .cast(),
                b.0
            );
            $index += stride;
            // second vector
            vst1q_s16(
                ($out)
                    .get_mut($index..$index + 8)
                    .unwrap()
                    .as_mut_ptr()
                    .cast(),
                b.1
            );
            $index += stride;
        };
    }
    // Pack and write the values back to the array
    permute_store!((row0.mm256), (row1.mm256), pos, out_vector);
    permute_store!((row2.mm256), (row3.mm256), pos, out_vector);
    permute_store!((row4.mm256), (row5.mm256), pos, out_vector);
    permute_store!((row6.mm256), (row7.mm256), pos, out_vector);
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn clamp_neon(reg: int16x8_t) -> int16x8_t {
    let min_s = vdupq_n_s16(0);
    let max_s = vdupq_n_s16(255);

    let max_v = vmaxq_s16(reg, min_s); //max(a,0)
    let min_v = vminq_s16(max_v, max_s); //min(max(a,0),255)
    min_v
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn clamp256_neon(reg: int16x8x2_t) -> int16x8x2_t {
    int16x8x2_t(clamp_neon(reg.0), clamp_neon(reg.1))
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_neon_clamp_256() {
        unsafe {
            let vals: [i16; 16] = [-1, -2, -3, 4, 256, 257, 258, 240, -1, 290, 2, 3, 4, 5, 6, 7];
            let loaded = vld1q_s16_x2(vals.as_ptr().cast());
            let shuffled = clamp256_neon(loaded);

            let mut result: [i16; 16] = [0; 16];

            vst1q_s16_x2(result.as_mut_ptr().cast(), shuffled);

            assert_eq!(
                result,
                [0, 0, 0, 4, 255, 255, 255, 240, 0, 255, 2, 3, 4, 5, 6, 7]
            )
        }
    }
}


// ---------------------------------------------------------------------------
// 4x4 IDCT (aarch64 NEON)
//
// Bit-exact port of `crate::idct::scalar::idct4x4`.  The coefficient block is
// only populated in its top-left 4x4 corner; the vertical pass produces eight
// rows of four columns and the horizontal pass expands those into eight rows
// of eight samples.  All integer arithmetic wraps exactly like the scalar
// implementation.
// ---------------------------------------------------------------------------

#[inline]
#[target_feature(enable = "neon")]
unsafe fn transpose4x4_i32(
    r0: int32x4_t, r1: int32x4_t, r2: int32x4_t, r3: int32x4_t,
) -> (int32x4_t, int32x4_t, int32x4_t, int32x4_t) {
    let t0 = vtrn1q_s32(r0, r1);
    let t1 = vtrn2q_s32(r0, r1);
    let t2 = vtrn1q_s32(r2, r3);
    let t3 = vtrn2q_s32(r2, r3);
    (
        vcombine_s32(vget_low_s32(t0), vget_low_s32(t2)),
        vcombine_s32(vget_low_s32(t1), vget_low_s32(t3)),
        vcombine_s32(vget_high_s32(t0), vget_high_s32(t2)),
        vcombine_s32(vget_high_s32(t1), vget_high_s32(t3)),
    )
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn transpose4x4_i16(
    r0: int16x4_t, r1: int16x4_t, r2: int16x4_t, r3: int16x4_t,
) -> (int16x4_t, int16x4_t, int16x4_t, int16x4_t) {
    let t0 = vtrn1_s16(r0, r1);
    let t1 = vtrn2_s16(r0, r1);
    let t2 = vtrn1_s16(r2, r3);
    let t3 = vtrn2_s16(r2, r3);
    let s0 = vreinterpret_s32_s16(t0);
    let s1 = vreinterpret_s32_s16(t1);
    let s2 = vreinterpret_s32_s16(t2);
    let s3 = vreinterpret_s32_s16(t3);
    (
        vreinterpret_s16_s32(vtrn1_s32(s0, s2)),
        vreinterpret_s16_s32(vtrn1_s32(s1, s3)),
        vreinterpret_s16_s32(vtrn2_s32(s0, s2)),
        vreinterpret_s16_s32(vtrn2_s32(s1, s3)),
    )
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn clamp_narrow_4x4(a: int32x4_t) -> int16x4_t {
    let lo = vdupq_n_s32(0);
    let hi = vdupq_n_s32(255);
    vmovn_s32(vminq_s32(vmaxq_s32(a, lo), hi))
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn idct4x4_rows(
    r0: int32x4_t, r1: int32x4_t, r2: int32x4_t, r3: int32x4_t,
    out: *mut i16, stride: usize,
) {
    // c*: one vector per column, lanes are the four rows of this group.
    let (c0, c1, c2, c3) = transpose4x4_i32(r0, r1, r2, r3);

    let t0 = vaddq_s32(vshlq_n_s32::<12>(c0), vdupq_n_s32(SCALE_BITS));
    let t2 = vmulq_n_s32(c2, 2217);
    let t3 = vmulq_n_s32(c2, 5352);
    let x0 = vaddq_s32(t0, t3);
    let x3 = vsubq_s32(t0, t3);
    let x1 = vaddq_s32(t0, t2);
    let x2 = vsubq_s32(t0, t2);

    let p5 = vmulq_n_s32(vaddq_s32(c3, c1), 4816);
    let p1 = vaddq_s32(p5, vmulq_n_s32(c1, -3685));
    let p2 = vaddq_s32(p5, vmulq_n_s32(c3, -10497));
    let q3 = vaddq_s32(p5, vmulq_n_s32(c1, 867));
    let q2 = vaddq_s32(p5, vmulq_n_s32(c3, -5945));
    let q1 = vaddq_s32(p2, vmulq_n_s32(c1, -1597));
    let q0 = vaddq_s32(p1, vmulq_n_s32(c3, -8034));

    let e0 = clamp_narrow_4x4(vshrq_n_s32::<17>(vaddq_s32(x0, q3)));
    let e1 = clamp_narrow_4x4(vshrq_n_s32::<17>(vaddq_s32(x1, q2)));
    let e2 = clamp_narrow_4x4(vshrq_n_s32::<17>(vaddq_s32(x2, q1)));
    let e3 = clamp_narrow_4x4(vshrq_n_s32::<17>(vaddq_s32(x3, q0)));
    let e4 = clamp_narrow_4x4(vshrq_n_s32::<17>(vsubq_s32(x3, q0)));
    let e5 = clamp_narrow_4x4(vshrq_n_s32::<17>(vsubq_s32(x2, q1)));
    let e6 = clamp_narrow_4x4(vshrq_n_s32::<17>(vsubq_s32(x1, q2)));
    let e7 = clamp_narrow_4x4(vshrq_n_s32::<17>(vsubq_s32(x0, q3)));

    let (a0, a1, a2, a3) = transpose4x4_i16(e0, e1, e2, e3);
    let (b0, b1, b2, b3) = transpose4x4_i16(e4, e5, e6, e7);

    vst1q_s16(out, vcombine_s16(a0, b0));
    vst1q_s16(out.add(stride), vcombine_s16(a1, b1));
    vst1q_s16(out.add(2 * stride), vcombine_s16(a2, b2));
    vst1q_s16(out.add(3 * stride), vcombine_s16(a3, b3));
}

/// 4x4 inverse DCT, bit-exact with `crate::idct::scalar::idct4x4`.
///
/// # Safety
/// `out_vector` must cover `8 * stride - (stride - 8)` i16 elements, matching
/// the contract of the other `IDCTPtr` implementations.
#[inline]
#[target_feature(enable = "neon")]
pub unsafe fn idct4x4_neon(in_vector: &mut [i32; 64], out_vector: &mut [i16], stride: usize) {
    let ptr = in_vector.as_mut_ptr();

    // Vertical pass over the four populated columns.
    let l0 = vld1q_s32(ptr);
    let l1 = vld1q_s32(ptr.add(8));
    let l2 = vld1q_s32(ptr.add(16));
    let l3 = vld1q_s32(ptr.add(24));

    let i0 = vaddq_s32(vshlq_n_s32::<12>(l0), vdupq_n_s32(512));
    let p1v = vmulq_n_s32(l2, 2217);
    let p3v = vmulq_n_s32(l2, 5352);
    let x0 = vaddq_s32(i0, p3v);
    let x1 = vaddq_s32(i0, p1v);
    let x2 = vsubq_s32(i0, p1v);
    let x3 = vsubq_s32(i0, p3v);

    let p5v = vmulq_n_s32(vaddq_s32(l3, l1), 4816);
    let p1b = vaddq_s32(p5v, vmulq_n_s32(l1, -3685));
    let p2b = vaddq_s32(p5v, vmulq_n_s32(l3, -10497));
    let t3 = vaddq_s32(p5v, vmulq_n_s32(l1, 867));
    let t2 = vaddq_s32(p5v, vmulq_n_s32(l3, -5945));
    let t1 = vaddq_s32(p2b, vmulq_n_s32(l1, -1597));
    let t0 = vaddq_s32(p1b, vmulq_n_s32(l3, -8034));

    let o0 = vshrq_n_s32::<10>(vaddq_s32(x0, t3));
    let o1 = vshrq_n_s32::<10>(vaddq_s32(x1, t2));
    let o2 = vshrq_n_s32::<10>(vaddq_s32(x2, t1));
    let o3 = vshrq_n_s32::<10>(vaddq_s32(x3, t0));
    let o4 = vshrq_n_s32::<10>(vsubq_s32(x3, t0));
    let o5 = vshrq_n_s32::<10>(vsubq_s32(x2, t1));
    let o6 = vshrq_n_s32::<10>(vsubq_s32(x1, t2));
    let o7 = vshrq_n_s32::<10>(vsubq_s32(x0, t3));

    vst1q_s32(ptr, o0);
    vst1q_s32(ptr.add(8), o1);
    vst1q_s32(ptr.add(16), o2);
    vst1q_s32(ptr.add(24), o3);
    vst1q_s32(ptr.add(32), o4);
    vst1q_s32(ptr.add(40), o5);
    vst1q_s32(ptr.add(48), o6);
    vst1q_s32(ptr.add(56), o7);

    // Horizontal pass, split into two groups of four rows.
    let out = out_vector.as_mut_ptr();
    idct4x4_rows(o0, o1, o2, o3, out, stride);
    idct4x4_rows(o4, o5, o6, o7, out.add(4 * stride), stride);

    // Restore the "only the first 4x4 block is non-zero" contract, like the
    // scalar implementation.
    core::ptr::write_bytes(ptr.add(32), 0, 4);
    core::ptr::write_bytes(ptr.add(40), 0, 4);
    core::ptr::write_bytes(ptr.add(48), 0, 4);
    core::ptr::write_bytes(ptr.add(56), 0, 4);
}

#[cfg(test)]
mod idct4x4_neon_tests {
    use super::idct4x4_neon;
    use crate::idct::scalar::idct4x4;

    #[test]
    fn idct4x4_neon_matches_scalar() {
        // xorshift32, keeps the test dependency-free.
        let mut state = 0x1234_5678u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for case in 0..2000 {
            let mut coeff = [0i32; 64];
            for slot in coeff.iter_mut().take(32) {
                *slot = (next() % 4096) as i32 - 2048;
            }
            let mut a = coeff;
            let mut b = coeff;
            let mut out_scalar = [0i16; 64];
            let mut out_neon = [0i16; 64];
            idct4x4(&mut a, &mut out_scalar, 8);
            unsafe { idct4x4_neon(&mut b, &mut out_neon, 8) };
            assert_eq!(out_scalar, out_neon, "mismatch in case {case}");
            assert_eq!(a, b, "clobber mismatch in case {case}");
        }
    }
}
